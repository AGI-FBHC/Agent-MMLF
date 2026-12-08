
# -*- coding: utf-8 -*-
import os
import sys
import argparse
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import random
from tqdm import tqdm
from torch.optim.lr_scheduler import SequentialLR, LinearLR, CosineAnnealingWarmRestarts

if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')
if hasattr(sys.stderr, 'reconfigure'):
    sys.stderr.reconfigure(encoding='utf-8')

from configs import load_config, get_dataset_config, list_datasets
from src.data.loader import create_dataloaders
from src.models.mmlf_net import MMLF
from src.utils.metrics import calculate_metrics
from src.utils.losses import DEFAULT_QUANTILES, MMLFLoss, semantic_behavior_alignment_loss
from src.utils.logger import TrainingLogger


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def train_model(dataset_name='gefcom2012', config=None, seed=42, epochs_override=None,
                device_index=0, run_id=None, max_batches=None):
    if config is None:
        config = load_config()

    cfg = get_dataset_config(config, dataset_name)
    train_cfg = config['training']['default']
    checkpoints_dir = config['project']['checkpoints_dir']
    logs_dir = config['project']['logs_dir']

    seq_len = cfg['seq_len']
    pred_len = cfg['pred_len']
    feature_dim = cfg['feature_dim']
    exog_dim = cfg['exog_dim']
    model_cfg = config.get('model', {}).get('mmlf', {})
    uncertainty_cfg = config.get('uncertainty', {})
    quantile_levels = tuple(uncertainty_cfg.get('quantiles', model_cfg.get('quantile_levels', DEFAULT_QUANTILES)))
    use_quantiles = bool(uncertainty_cfg.get('enabled', False))
    pinball_weight = float(uncertainty_cfg.get('pinball_weight', model_cfg.get('pinball_weight', 0.2)))
    alignment_weight = float(uncertainty_cfg.get('alignment_weight', model_cfg.get('alignment_weight', 0.1)))
    learning_rate = cfg['learning_rate']
    epochs = epochs_override or cfg['epochs']
    patience = cfg['patience']
    warmup_epochs = train_cfg['warmup_epochs']

    set_seed(seed)
    device = torch.device(f"cuda:{device_index}" if torch.cuda.is_available() else "cpu")
    print(f"📌 数据集: {cfg['name']}")
    print(f"📌 使用设备: {device}")

    run_id = run_id or f"seed{seed}"
    logger = TrainingLogger(logs_dir, f"{dataset_name}_{run_id}")
    logger.log_training_start({
        'seq_len': seq_len,
        'pred_len': pred_len,
        'feature_dim': feature_dim,
        'learning_rate': learning_rate,
        'epochs': epochs,
        'patience': patience,
        'seed': seed,
        'run_id': run_id,
        'device': str(device)
    })

    model_save_path = os.path.join(checkpoints_dir, f'mmlf_{dataset_name}_{run_id}_best.pth')

    print("📥 加载数据中...")
    train_loader, val_loader, test_loader, scaler = create_dataloaders(dataset_name, config)
    dataset_contract = train_loader.dataset

    model = MMLF(
        seq_len=seq_len,
        pred_len=pred_len,
        feature_dim=feature_dim,
        exog_dim=dataset_contract.exog_dim,
        exog_mode=cfg.get('exog_mode', 'auto'),
        steps_per_day=cfg.get('steps_per_day', 24),
        steps_per_week=cfg.get('steps_per_week', 168),
        quantile_levels=quantile_levels,
        behavior_dim=dataset_contract.behavior_dim,
        num_nodes=dataset_contract.node_count,
        future_exog_dim=dataset_contract.exog_dim,
    ).to(device)

    criterion = MMLFLoss(quantile_levels=quantile_levels, pinball_weight=pinball_weight)
    optimizer = optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=train_cfg['weight_decay'])

    warmup_scheduler = LinearLR(optimizer, start_factor=0.1, end_factor=1.0, total_iters=warmup_epochs)
    main_scheduler = CosineAnnealingWarmRestarts(optimizer, T_0=10, T_mult=2, eta_min=1e-6)
    scheduler = SequentialLR(optimizer, schedulers=[warmup_scheduler, main_scheduler], milestones=[warmup_epochs])

    best_val_loss = float('inf')
    best_epoch = 0
    early_stop_counter = 0

    for epoch in range(epochs):
        model.train()
        train_loss_total = 0.0

        train_bar = tqdm(train_loader, desc=f"Epoch [{epoch+1}/{epochs}] Train")
        train_batches = 0
        for batch in train_bar:
            if max_batches is not None and train_batches >= max_batches:
                break
            for key in batch:
                batch[key] = batch[key].to(device)

            optimizer.zero_grad()
            outputs, aux = model(batch, return_quantiles=use_quantiles, return_aux=True)
            loss = criterion(outputs, batch['target'])
            if alignment_weight:
                loss = loss + alignment_weight * semantic_behavior_alignment_loss(
                    aux['semantic_nodes'], aux['behavior_nodes'],
                )

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=train_cfg['clip_grad'])
            optimizer.step()

            train_loss_total += loss.item()
            train_batches += 1
            train_bar.set_postfix({'Loss': f"{loss.item():.4f}"})

        avg_train_loss = train_loss_total / max(1, train_batches)

        model.eval()
        val_loss_total = 0.0

        with torch.no_grad():
            val_batches = 0
            for batch in val_loader:
                if max_batches is not None and val_batches >= max_batches:
                    break
                for key in batch:
                    batch[key] = batch[key].to(device)
                outputs, aux = model(batch, return_quantiles=use_quantiles, return_aux=True)
                loss = criterion(outputs, batch['target'])
                if alignment_weight:
                    loss = loss + alignment_weight * semantic_behavior_alignment_loss(
                        aux['semantic_nodes'], aux['behavior_nodes'],
                    )
                val_loss_total += loss.item()
                val_batches += 1

        avg_val_loss = val_loss_total / max(1, val_batches)

        current_lr = optimizer.param_groups[0]['lr']
        print(f"📊 Epoch {epoch+1} 总结 | Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f} | LR: {current_lr:.6f}")

        logger.log_epoch(epoch + 1, avg_train_loss, avg_val_loss, current_lr)

        scheduler.step()

        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            best_epoch = epoch + 1
            early_stop_counter = 0
            torch.save(model.state_dict(), model_save_path)
            print(f"✨ 发现更好的模型，已保存至 {model_save_path}")
            logger.log_best_model(epoch + 1, avg_val_loss)
        else:
            early_stop_counter += 1
            if early_stop_counter >= patience:
                print(f"⏹️ 连续 {patience} 轮验证集 Loss 未下降，触发 Early Stopping！")
                logger.log_early_stopping(epoch + 1)
                break

    logger.log_training_end(best_epoch, best_val_loss)
    print(f"\n🏁 {dataset_name} 训练完成！")


def main():
    parser = argparse.ArgumentParser(description='MMLF 模型训练脚本')
    parser.add_argument('--dataset', type=str, default='gefcom2012',
                       help='数据集名称')
    parser.add_argument('--config', type=str, default=None,
                       help='配置文件路径（可选）')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--epochs', type=int, default=None)
    parser.add_argument('--device-index', type=int, default=0)
    parser.add_argument('--run-id', type=str, default=None)
    parser.add_argument('--max-batches', type=int, default=None)
    args = parser.parse_args()

    config = load_config(args.config)
    available_datasets = list_datasets(config)

    if args.dataset not in available_datasets:
        print(f"❌ 未知数据集: {args.dataset}")
        print(f"📋 可用数据集: {', '.join(available_datasets)}")
        return

    train_model(args.dataset, config, seed=args.seed, epochs_override=args.epochs,
                device_index=args.device_index, run_id=args.run_id,
                max_batches=args.max_batches)


if __name__ == "__main__":
    main()
