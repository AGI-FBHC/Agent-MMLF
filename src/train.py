
# -*- coding: utf-8 -*-
import os
import argparse
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from tqdm import tqdm
from torch.optim.lr_scheduler import SequentialLR, LinearLR, CosineAnnealingWarmRestarts

from configs import load_config, get_dataset_config, list_datasets
from datasets.data_loader import create_dataloaders
from models.mmlf.mmlf_net import MMLF
from utils.metrics import calculate_metrics
from utils.logger import TrainingLogger


def train_model(dataset_name='gefcom2012', config=None):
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
    learning_rate = cfg['learning_rate']
    epochs = cfg['epochs']
    patience = cfg['patience']
    warmup_epochs = train_cfg['warmup_epochs']
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"📌 数据集: {cfg['name']}")
    print(f"📌 使用设备: {device}")
    
    logger = TrainingLogger(logs_dir, dataset_name)
    logger.log_training_start({
        'seq_len': seq_len,
        'pred_len': pred_len,
        'feature_dim': feature_dim,
        'learning_rate': learning_rate,
        'epochs': epochs,
        'patience': patience
    })
    
    model_save_path = os.path.join(checkpoints_dir, f'mmlf_{dataset_name}_best.pth')
    
    print("📥 加载数据中...")
    train_loader, val_loader, test_loader, scaler = create_dataloaders(dataset_name, config)
    
    model = MMLF(seq_len=seq_len, pred_len=pred_len, feature_dim=feature_dim, exog_dim=exog_dim).to(device)
    
    criterion = nn.MSELoss()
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
        for batch in train_bar:
            for key in batch:
                batch[key] = batch[key].to(device)
            
            optimizer.zero_grad()
            outputs = model(batch)
            loss = criterion(outputs, batch['target'])
            
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=train_cfg['clip_grad'])
            optimizer.step()
            
            train_loss_total += loss.item()
            train_bar.set_postfix({'Loss': f"{loss.item():.4f}"})
            
        avg_train_loss = train_loss_total / len(train_loader)
        
        model.eval()
        val_loss_total = 0.0
        
        with torch.no_grad():
            for batch in val_loader:
                for key in batch:
                    batch[key] = batch[key].to(device)
                outputs = model(batch)
                loss = criterion(outputs, batch['target'])
                val_loss_total += loss.item()
                
        avg_val_loss = val_loss_total / len(val_loader)
        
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
    args = parser.parse_args()
    
    config = load_config(args.config)
    available_datasets = list_datasets(config)
    
    if args.dataset not in available_datasets:
        print(f"❌ 未知数据集: {args.dataset}")
        print(f"📋 可用数据集: {', '.join(available_datasets)}")
        return
    
    train_model(args.dataset, config)


if __name__ == "__main__":
    main()

