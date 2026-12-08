
# -*- coding: utf-8 -*-
import os
import sys
import argparse
import torch
import numpy as np
from tqdm import tqdm
import matplotlib.pyplot as plt
from scipy import stats
plt.switch_backend('agg')

if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')
if hasattr(sys.stderr, 'reconfigure'):
    sys.stderr.reconfigure(encoding='utf-8')

from configs import load_config, get_dataset_config, list_datasets
from src.data.loader import create_dataloaders
from src.models.mmlf_net import MMLF
from src.utils.metrics import calculate_metrics
from src.utils.losses import DEFAULT_QUANTILES, select_median_prediction


def test_model(dataset_name='gefcom2012', config=None, run_id=None, device_index=0,
               max_batches=None, skip_plots=False):
    """
    MMLF 模型测试脚本 - 生成预测对比图和误差分布图
    """
    if config is None:
        config = load_config()

    cfg = get_dataset_config(config, dataset_name)
    checkpoints_dir = config['project']['checkpoints_dir']
    results_dir = config['project']['results_dir']

    seq_len = cfg['seq_len']
    pred_len = cfg['pred_len']
    feature_dim = cfg['feature_dim']
    exog_dim = cfg['exog_dim']
    model_cfg = config.get('model', {}).get('mmlf', {})
    uncertainty_cfg = config.get('uncertainty', {})
    quantile_levels = tuple(uncertainty_cfg.get('quantiles', model_cfg.get('quantile_levels', DEFAULT_QUANTILES)))
    use_quantiles = bool(uncertainty_cfg.get('enabled', False))

    device = torch.device(f"cuda:{device_index}" if torch.cuda.is_available() else "cpu")
    print(f"📌 数据集: {cfg['name']}")
    print(f"📌 使用设备: {device}")

    checkpoint_name = f'mmlf_{dataset_name}_{run_id}_best.pth' if run_id else f'mmlf_{dataset_name}_best.pth'
    model_save_path = os.path.join(checkpoints_dir, checkpoint_name)

    if not os.path.exists(model_save_path):
        print(f"❌ 未找到模型文件: {model_save_path}")
        print(f"请先运行训练脚本: python train.py --dataset {dataset_name}")
        return

    print("📥 加载数据中...")
    _, _, test_loader, scaler = create_dataloaders(dataset_name, config)
    dataset_contract = test_loader.dataset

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
    model.load_state_dict(torch.load(model_save_path, map_location=device, weights_only=True))
    model.eval()

    print("🧪 开始测试...")

    all_preds = []
    all_targets = []

    with torch.no_grad():
        for batch_index, batch in enumerate(tqdm(test_loader, desc="Testing")):
            if max_batches is not None and batch_index >= max_batches:
                break
            for key in batch:
                batch[key] = batch[key].to(device)

            outputs = model(batch, return_quantiles=use_quantiles)
            outputs = select_median_prediction(outputs, quantile_levels)

            all_preds.append(outputs.cpu().numpy())
            all_targets.append(batch['target'].cpu().numpy())

    if not all_preds:
        print("❌ 测试数据为空")
        return

    all_preds = np.concatenate(all_preds, axis=0)
    all_targets = np.concatenate(all_targets, axis=0)

    all_preds_original = scaler.inverse_transform(all_preds.reshape(-1, 1)).reshape(all_preds.shape)
    all_targets_original = scaler.inverse_transform(all_targets.reshape(-1, 1)).reshape(all_targets.shape)

    metrics = calculate_metrics(all_targets_original, all_preds_original)

    print("\n" + "="*50)
    print(f"📊 {dataset_name.upper()} 测试结果")
    print("="*50)

    print("\n📈 绝对误差指标:")
    print(f"  MAE   : {metrics['MAE']:.4f}")
    print(f"  MSE   : {metrics['MSE']:.4f}")
    print(f"  RMSE  : {metrics['RMSE']:.4f}")

    print("\n📉 相对误差指标:")
    print(f"  MAPE  : {metrics['MAPE']:.4f}")
    print(f"  sMAPE : {metrics['sMAPE']:.4f}")
    print(f"  MASE  : {metrics['MASE']:.4f}")

    print("\n📊 趋势指标:")
    print(f"  R2    : {metrics['R2']:.4f}")
    print(f"  CORR  : {metrics['CORR']:.4f}")
    print(f"  DA    : {metrics['DA']:.4f}")

    result_suffix = f'_{run_id}' if run_id else ''
    result_save_path = os.path.join(results_dir, f'{dataset_name}{result_suffix}_results.npy')
    np.save(result_save_path, {
        'predictions': all_preds_original,
        'targets': all_targets_original,
        'metrics': metrics
    })
    print(f"\n💾 结果已保存至: {result_save_path}")
    if skip_plots:
        return

    flat_true = all_targets_original.reshape(-1)
    flat_pred = all_preds_original.reshape(-1)
    steps_per_day = float(cfg.get('steps_per_day', 24))
    steps_per_hour = max(steps_per_day / 24.0, 1e-8)
    time_steps = np.arange(len(flat_true)) / steps_per_hour

    errors = flat_pred - flat_true

    print(f"\n🎨 生成预测对比图...")
    figures_dir = os.path.join(config['project']['figures_dir'], 'test')
    os.makedirs(figures_dir, exist_ok=True)
    plot_save_path = os.path.join(figures_dir, f'{dataset_name}{result_suffix}_prediction_comparison.png')

    num_segments = all_preds_original.shape[0]

    segment_48h_mae = []
    for i in range(num_segments - 1):
        true_48h = np.concatenate([all_targets_original[i, :, 0], all_targets_original[i+1, :, 0]])
        pred_48h = np.concatenate([all_preds_original[i, :, 0], all_preds_original[i+1, :, 0]])
        mae_48h = np.mean(np.abs(true_48h - pred_48h))
        segment_48h_mae.append((i, mae_48h))

    segment_48h_mae.sort(key=lambda x: x[1])

    best_48h_idx = segment_48h_mae[0][0]
    best_48h_mae = segment_48h_mae[0][1]

    median_48h_idx = segment_48h_mae[len(segment_48h_mae) // 2][0]
    median_48h_mae = segment_48h_mae[len(segment_48h_mae) // 2][1]

    import random
    random_48h_idx = random.randint(0, num_segments - 2)
    random_48h_mae = [s[1] for s in segment_48h_mae if s[0] == random_48h_idx][0]

    fig = plt.figure(figsize=(24, 14))
    gs = fig.add_gridspec(3, 3, height_ratios=[1, 1, 1], hspace=0.3, wspace=0.25)

    ax1 = fig.add_subplot(gs[0, :])
    ax1.plot(time_steps, flat_true, linewidth=1.5, color='#1f77b4')
    ax1.set_ylabel('Load', fontsize=12)
    ax1.set_title('True Load', fontsize=14, fontweight='bold')
    ax1.grid(True, alpha=0.3)
    ax1.set_xlim(0, time_steps[-1])
    xticks = np.arange(0, len(flat_true), steps_per_day)
    ax1.set_xticks(xticks / steps_per_hour)
    ax1.set_xticklabels([f'{i / steps_per_day:g}d' for i in xticks], fontsize=10)

    ax2 = fig.add_subplot(gs[1, :])
    ax2.plot(time_steps, flat_pred, linewidth=1.5, color='#ff7f0e')
    ax2.set_ylabel('Load', fontsize=12)
    ax2.set_title('Predicted Load', fontsize=14, fontweight='bold')
    ax2.grid(True, alpha=0.3)
    ax2.set_xlim(0, time_steps[-1])
    ax2.set_xticks(xticks / steps_per_hour)
    ax2.set_xticklabels([f'{i / steps_per_day:g}d' for i in xticks], fontsize=10)

    time_forecast = np.arange(2 * pred_len) / steps_per_hour
    forecast_hours = 2 * pred_len / steps_per_hour
    horizon_label = f'{forecast_hours:g}h'

    ax_best = fig.add_subplot(gs[2, 0])
    true_best = np.concatenate([all_targets_original[best_48h_idx, :, 0], all_targets_original[best_48h_idx+1, :, 0]])
    pred_best = np.concatenate([all_preds_original[best_48h_idx, :, 0], all_preds_original[best_48h_idx+1, :, 0]])
    ax_best.plot(time_forecast, true_best, label='True', linewidth=2, color='#1f77b4')
    ax_best.plot(time_forecast, pred_best, label='Pred', linewidth=2, color='#ff7f0e', linestyle='--')
    ax_best.set_title(f'Best {horizon_label} (MAE: {best_48h_mae:.1f})\nModel Upper Bound', fontsize=11, fontweight='bold')
    ax_best.set_xlabel('Hour', fontsize=10)
    ax_best.set_ylabel('Load', fontsize=10)
    ax_best.legend(fontsize=9, loc='upper right')
    ax_best.grid(True, alpha=0.3)
    ax_best.set_xlim(0, time_forecast[-1])

    ax_median = fig.add_subplot(gs[2, 1])
    true_median = np.concatenate([all_targets_original[median_48h_idx, :, 0], all_targets_original[median_48h_idx+1, :, 0]])
    pred_median = np.concatenate([all_preds_original[median_48h_idx, :, 0], all_preds_original[median_48h_idx+1, :, 0]])
    ax_median.plot(time_forecast, true_median, label='True', linewidth=2, color='#1f77b4')
    ax_median.plot(time_forecast, pred_median, label='Pred', linewidth=2, color='#ff7f0e', linestyle='--')
    ax_median.set_title(f'Typical {horizon_label} (MAE: {median_48h_mae:.1f})\nAverage Performance', fontsize=11, fontweight='bold')
    ax_median.set_xlabel('Hour', fontsize=10)
    ax_median.set_ylabel('Load', fontsize=10)
    ax_median.legend(fontsize=9, loc='upper right')
    ax_median.grid(True, alpha=0.3)
    ax_median.set_xlim(0, time_forecast[-1])

    ax_random = fig.add_subplot(gs[2, 2])
    true_random = np.concatenate([all_targets_original[random_48h_idx, :, 0], all_targets_original[random_48h_idx+1, :, 0]])
    pred_random = np.concatenate([all_preds_original[random_48h_idx, :, 0], all_preds_original[random_48h_idx+1, :, 0]])
    ax_random.plot(time_forecast, true_random, label='True', linewidth=2, color='#1f77b4')
    ax_random.plot(time_forecast, pred_random, label='Pred', linewidth=2, color='#ff7f0e', linestyle='--')
    ax_random.set_title(f'Random {horizon_label} (MAE: {random_48h_mae:.1f})\nGeneralization', fontsize=11, fontweight='bold')
    ax_random.set_xlabel('Hour', fontsize=10)
    ax_random.set_ylabel('Load', fontsize=10)
    ax_random.legend(fontsize=9, loc='upper right')
    ax_random.grid(True, alpha=0.3)
    ax_random.set_xlim(0, time_forecast[-1])

    plt.suptitle(f'Load Prediction Comparison ({len(flat_true) / steps_per_hour:.0f} h)', fontsize=16, fontweight='bold', y=0.98)
    plt.savefig(plot_save_path, dpi=300, bbox_inches='tight')
    plt.close()

    print(f"   图表已保存至: {plot_save_path}")

    print(f"\n🎨 生成误差分布图...")
    error_plot_path = os.path.join(figures_dir, f'{dataset_name}{result_suffix}_error_distribution.png')

    fig_err, ax_err = plt.subplots(figsize=(12, 6))

    n, bins, patches = ax_err.hist(errors, bins=50, density=True, alpha=0.7, color='#2ca02c', edgecolor='white', label='Error Distribution')

    mu, std = stats.norm.fit(errors)
    x = np.linspace(errors.min(), errors.max(), 100)
    p = stats.norm.pdf(x, mu, std)
    ax_err.plot(x, p, 'r-', linewidth=2, label=f'Normal Fit (μ={mu:.1f}, σ={std:.1f})')

    mean_err = np.mean(errors)
    std_err = np.std(errors)
    skewness = stats.skew(errors)
    kurtosis = stats.kurtosis(errors)

    stats_text = f'Mean: {mean_err:.1f}\nStd: {std_err:.1f}\nSkewness: {skewness:.2f}\nKurtosis: {kurtosis:.2f}'
    ax_err.text(0.02, 0.95, stats_text, transform=ax_err.transAxes, fontsize=11,
                verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

    ax_err.axvline(x=0, color='red', linestyle='--', linewidth=1.5, alpha=0.7, label='Zero Error')
    ax_err.set_xlabel('Prediction Error (Pred - True)', fontsize=12)
    ax_err.set_ylabel('Density', fontsize=12)
    ax_err.set_title('Error Distribution', fontsize=14, fontweight='bold')
    ax_err.legend(fontsize=10, loc='upper right')
    ax_err.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(error_plot_path, dpi=300, bbox_inches='tight')
    plt.close()

    print(f"   图表已保存至: {error_plot_path}")


def main():
    parser = argparse.ArgumentParser(description='MMLF 模型测试脚本')
    parser.add_argument('--dataset', type=str, default='gefcom2012',
                       help='数据集名称')
    parser.add_argument('--config', type=str, default=None,
                       help='配置文件路径（可选）')
    parser.add_argument('--run-id', type=str, default=None)
    parser.add_argument('--device-index', type=int, default=0)
    parser.add_argument('--max-batches', type=int, default=None)
    parser.add_argument('--skip-plots', action='store_true')
    args = parser.parse_args()

    config = load_config(args.config)
    available_datasets = list_datasets(config)

    if args.dataset not in available_datasets:
        print(f"❌ 未知数据集: {args.dataset}")
        print(f"📋 可用数据集: {', '.join(available_datasets)}")
        return

    test_model(args.dataset, config, run_id=args.run_id, device_index=args.device_index,
               max_batches=args.max_batches, skip_plots=args.skip_plots)


if __name__ == "__main__":
    main()
