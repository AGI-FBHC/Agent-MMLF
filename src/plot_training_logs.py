
# -*- coding: utf-8 -*-
import os
import argparse
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from glob import glob
plt.switch_backend('agg')


def plot_training_curves(csv_path, save_dir):
    """
    根据训练日志 CSV 生成学术论文常用图表
    
    Args:
        csv_path: CSV 文件路径
        save_dir: 图片保存目录
    """
    df = pd.read_csv(csv_path)
    
    if len(df) == 0:
        print(f"⚠️ CSV 文件为空: {csv_path}")
        return
    
    os.makedirs(save_dir, exist_ok=True)
    
    dataset_name = os.path.basename(csv_path).split('_')[0]
    
    # ========================================
    # 图1: Loss 曲线图（训练集 vs 验证集）
    # ========================================
    fig, ax = plt.subplots(figsize=(10, 6))
    
    epochs = df['epoch'].values
    train_loss = df['train_loss'].values
    val_loss = df['val_loss'].values
    
    ax.plot(epochs, train_loss, 'b-', linewidth=2, label='Train Loss', marker='o', markersize=4)
    ax.plot(epochs, val_loss, 'r-', linewidth=2, label='Val Loss', marker='s', markersize=4)
    
    best_epoch = df.loc[df['val_loss'].idxmin(), 'epoch']
    best_val_loss = df['val_loss'].min()
    ax.axvline(x=best_epoch, color='green', linestyle='--', linewidth=1.5, alpha=0.7, label=f'Best Epoch: {int(best_epoch)}')
    ax.scatter([best_epoch], [best_val_loss], color='green', s=100, zorder=5, marker='*')
    
    ax.set_xlabel('Epoch', fontsize=12)
    ax.set_ylabel('Loss (MSE)', fontsize=12)
    ax.set_title(f'Training and Validation Loss - {dataset_name.upper()}', fontsize=14, fontweight='bold')
    ax.legend(fontsize=11, loc='upper right')
    ax.grid(True, alpha=0.3)
    ax.set_xlim(1, len(epochs))
    
    plt.tight_layout()
    loss_curve_path = os.path.join(save_dir, f'{dataset_name}_loss_curve.png')
    plt.savefig(loss_curve_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"   📈 Loss 曲线图已保存: {loss_curve_path}")
    
    # ========================================
    # 图2: 学习率变化曲线
    # ========================================
    fig, ax = plt.subplots(figsize=(10, 6))
    
    lr = df['lr'].values
    ax.plot(epochs, lr, 'g-', linewidth=2, label='Learning Rate', marker='o', markersize=4)
    
    ax.set_xlabel('Epoch', fontsize=12)
    ax.set_ylabel('Learning Rate', fontsize=12)
    ax.set_title(f'Learning Rate Schedule - {dataset_name.upper()}', fontsize=14, fontweight='bold')
    ax.legend(fontsize=11, loc='upper right')
    ax.grid(True, alpha=0.3)
    ax.set_xlim(1, len(epochs))
    ax.ticklabel_format(axis='y', style='scientific', scilimits=(0, 0))
    
    plt.tight_layout()
    lr_curve_path = os.path.join(save_dir, f'{dataset_name}_lr_curve.png')
    plt.savefig(lr_curve_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"   📈 学习率曲线图已保存: {lr_curve_path}")
    
    # ========================================
    # 图3: 综合训练过程图（学术论文常用）
    # ========================================
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # 3.1 Loss 曲线
    ax1 = axes[0, 0]
    ax1.plot(epochs, train_loss, 'b-', linewidth=2, label='Train Loss')
    ax1.plot(epochs, val_loss, 'r-', linewidth=2, label='Val Loss')
    ax1.axvline(x=best_epoch, color='green', linestyle='--', linewidth=1.5, alpha=0.7)
    ax1.scatter([best_epoch], [best_val_loss], color='green', s=100, zorder=5, marker='*')
    ax1.set_xlabel('Epoch', fontsize=11)
    ax1.set_ylabel('Loss', fontsize=11)
    ax1.set_title('Loss Curves', fontsize=12, fontweight='bold')
    ax1.legend(fontsize=10)
    ax1.grid(True, alpha=0.3)
    
    # 3.2 学习率
    ax2 = axes[0, 1]
    ax2.plot(epochs, lr, 'g-', linewidth=2)
    ax2.set_xlabel('Epoch', fontsize=11)
    ax2.set_ylabel('Learning Rate', fontsize=11)
    ax2.set_title('Learning Rate Schedule', fontsize=12, fontweight='bold')
    ax2.grid(True, alpha=0.3)
    ax2.ticklabel_format(axis='y', style='scientific', scilimits=(0, 0))
    
    # 3.3 过拟合分析（Train/Val Loss 比值）
    ax3 = axes[1, 0]
    ratio = train_loss / (val_loss + 1e-8)
    ax3.plot(epochs, ratio, 'm-', linewidth=2, label='Train/Val Ratio')
    ax3.axhline(y=1.0, color='gray', linestyle='--', linewidth=1, alpha=0.7, label='Ratio = 1')
    ax3.fill_between(epochs, 0.9, 1.1, alpha=0.2, color='green', label='Good Fit Zone')
    ax3.set_xlabel('Epoch', fontsize=11)
    ax3.set_ylabel('Train/Val Loss Ratio', fontsize=11)
    ax3.set_title('Overfitting Analysis', fontsize=12, fontweight='bold')
    ax3.legend(fontsize=10)
    ax3.grid(True, alpha=0.3)
    
    # 3.4 收敛速度（Val Loss 的移动平均）
    ax4 = axes[1, 1]
    window = min(5, len(val_loss))
    if window > 1:
        val_loss_ma = np.convolve(val_loss, np.ones(window)/window, mode='valid')
        epochs_ma = epochs[window-1:]
        ax4.plot(epochs, val_loss, 'r-', linewidth=1, alpha=0.5, label='Val Loss')
        ax4.plot(epochs_ma, val_loss_ma, 'b-', linewidth=2, label=f'MA-{window}')
    else:
        ax4.plot(epochs, val_loss, 'r-', linewidth=2, label='Val Loss')
    ax4.set_xlabel('Epoch', fontsize=11)
    ax4.set_ylabel('Val Loss', fontsize=11)
    ax4.set_title('Convergence Analysis', fontsize=12, fontweight='bold')
    ax4.legend(fontsize=10)
    ax4.grid(True, alpha=0.3)
    
    plt.suptitle(f'Training Process Overview - {dataset_name.upper()}', fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    overview_path = os.path.join(save_dir, f'{dataset_name}_training_overview.png')
    plt.savefig(overview_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"   📈 综合训练图已保存: {overview_path}")
    
    # ========================================
    # 图4: 对数尺度 Loss 曲线（学术论文常用）
    # ========================================
    fig, ax = plt.subplots(figsize=(10, 6))
    
    ax.semilogy(epochs, train_loss, 'b-', linewidth=2, label='Train Loss', marker='o', markersize=4)
    ax.semilogy(epochs, val_loss, 'r-', linewidth=2, label='Val Loss', marker='s', markersize=4)
    ax.axvline(x=best_epoch, color='green', linestyle='--', linewidth=1.5, alpha=0.7, label=f'Best Epoch: {int(best_epoch)}')
    
    ax.set_xlabel('Epoch', fontsize=12)
    ax.set_ylabel('Loss (log scale)', fontsize=12)
    ax.set_title(f'Training Convergence (Log Scale) - {dataset_name.upper()}', fontsize=14, fontweight='bold')
    ax.legend(fontsize=11, loc='upper right')
    ax.grid(True, alpha=0.3, which='both')
    ax.set_xlim(1, len(epochs))
    
    plt.tight_layout()
    log_loss_path = os.path.join(save_dir, f'{dataset_name}_loss_log_scale.png')
    plt.savefig(log_loss_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"   📈 对数尺度 Loss 图已保存: {log_loss_path}")
    
    return {
        'loss_curve': loss_curve_path,
        'lr_curve': lr_curve_path,
        'training_overview': overview_path,
        'log_loss': log_loss_path
    }


def find_latest_csv(logs_dir, dataset_name=None):
    """查找最新的 CSV 文件"""
    if dataset_name:
        pattern = os.path.join(logs_dir, f'{dataset_name}_metrics_*.csv')
    else:
        pattern = os.path.join(logs_dir, '*_metrics_*.csv')
    
    csv_files = glob(pattern)
    
    if not csv_files:
        return None
    
    csv_files.sort(key=os.path.getmtime, reverse=True)
    return csv_files[0]


def main():
    parser = argparse.ArgumentParser(description='训练日志可视化工具')
    parser.add_argument('--csv', type=str, default=None,
                       help='CSV 文件路径（可选，默认使用最新的）')
    parser.add_argument('--dataset', type=str, default=None,
                       help='数据集名称（可选，用于查找最新 CSV）')
    parser.add_argument('--logs-dir', type=str, default=None,
                       help='日志目录（默认使用项目 experiments/logs）')
    parser.add_argument('--save-dir', type=str, default=None,
                       help='图片保存目录（默认与日志目录相同）')
    args = parser.parse_args()
    
    project_root = os.path.dirname(os.path.abspath(__file__))
    
    if args.logs_dir:
        logs_dir = args.logs_dir
    else:
        logs_dir = os.path.join(project_root, 'experiments', 'logs')
    
    if args.csv:
        csv_path = args.csv
    else:
        csv_path = find_latest_csv(logs_dir, args.dataset)
        if not csv_path:
            print(f"❌ 未找到 CSV 文件，请检查目录: {logs_dir}")
            print(f"   提示: 先运行训练脚本生成日志")
            return
    
    print(f"📊 处理 CSV 文件: {csv_path}")
    
    figures_dir = os.path.join(project_root, 'experiments', 'figures', 'training')
    save_dir = args.save_dir if args.save_dir else figures_dir
    
    print(f"\n🎨 生成训练可视化图表...")
    plot_training_curves(csv_path, save_dir)
    
    print(f"\n✅ 所有图表已保存至: {save_dir}")


if __name__ == "__main__":
    main()
