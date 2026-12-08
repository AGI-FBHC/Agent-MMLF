
import torch
from torch.utils.data import Dataset, DataLoader
import sys
import os
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from configs import get_dataset_config, load_config
from .preprocessing import get_dataset_data
from .canonical_loader import create_canonical_dataloaders


class MMLFDataset(Dataset):
    def __init__(self, X_history, X_exog, Y_target, X_spatial=None, X_semantic=None,
                 max_nodes=1, seq_len=96):
        """
        初始化 MMLF 数据集
        """
        self.X_history = torch.tensor(X_history, dtype=torch.float32)
        self.X_exog = torch.tensor(X_exog, dtype=torch.float32)
        self.Y_target = torch.tensor(Y_target, dtype=torch.float32)

        self.seq_len = seq_len
        self.max_nodes = max_nodes

        self.has_spatial = X_spatial is not None
        self.has_semantic = X_semantic is not None

        if self.has_spatial:
            self.X_spatial = torch.tensor(X_spatial, dtype=torch.float32)
        if self.has_semantic:
            self.X_semantic = torch.tensor(X_semantic, dtype=torch.float32)

    def __len__(self):
        return len(self.X_history)

    def __getitem__(self, idx):
        hist = self.X_history[idx]
        exog = self.X_exog[idx]
        target = self.Y_target[idx]

        dummy_spatial = torch.zeros((self.max_nodes, self.seq_len, 1), dtype=torch.float32)
        dummy_semantic = torch.zeros((1, 768), dtype=torch.float32)

        spatial = self.X_spatial[idx] if self.has_spatial else dummy_spatial
        semantic = self.X_semantic[idx] if self.has_semantic else dummy_semantic

        return {
            'history': hist,
            'exog': exog,
            'spatial': spatial,
            'semantic': semantic,
            'target': target
        }


class UCIELDWindowDataset(Dataset):
    """Lazy UCI-ELD windows; avoids materializing a 370-node window tensor."""
    def __init__(self, load_scaled, aggregate_scaled, timestamps, indices, seq_len, pred_len):
        self.load_scaled = load_scaled
        self.aggregate_scaled = aggregate_scaled
        self.timestamps = timestamps
        self.indices = np.asarray(indices, dtype=np.int64)
        self.seq_len = seq_len
        self.pred_len = pred_len

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        start = int(self.indices[idx])
        split = start + self.seq_len
        history_nodes = self.load_scaled[start:split]
        history = self.aggregate_scaled[start:split]
        target = self.aggregate_scaled[split:split + self.pred_len]
        ts = self.timestamps[start:split]
        exog = np.column_stack([
            ts.hour,
            ts.dayofweek,
            ts.month,
            (ts.dayofweek >= 5).astype(np.int64),
            np.zeros(len(ts), dtype=np.int64),
        ]).astype(np.float32)
        return {
            'history': torch.from_numpy(history),
            'exog': torch.from_numpy(exog),
            'spatial': torch.from_numpy(history_nodes.T[:, :, None]),
            'semantic': torch.zeros((1, 768), dtype=torch.float32),
            'target': torch.from_numpy(target),
        }


def create_uci_eld_dataloaders(cfg, batch_size, train_ratio, val_ratio):
    parquet_path = os.path.join(cfg['data_dir'], cfg.get('file_name', 'electricity_load_2011_2014_full.parquet'))
    df = pd.read_parquet(parquet_path)
    timestamps = pd.DatetimeIndex(pd.to_datetime(df.pop('datetime')))
    load_values = df.to_numpy(dtype=np.float32, copy=True)
    seq_len, pred_len = cfg['seq_len'], cfg['pred_len']
    total_windows = len(load_values) - seq_len - pred_len + 1
    train_boundary = int(len(load_values) * train_ratio)
    val_boundary = int(len(load_values) * (train_ratio + val_ratio))

    # Targets are disjoint across splits; validation/test history may use earlier observations.
    target_starts = np.arange(total_windows) + seq_len
    split_indices = {
        'train': np.where(target_starts + pred_len <= train_boundary)[0],
        'val': np.where((target_starts >= train_boundary) & (target_starts + pred_len <= val_boundary))[0],
        'test': np.where(target_starts >= val_boundary)[0],
    }
    aggregate = load_values.sum(axis=1, keepdims=True)
    target_scaler = StandardScaler().fit(aggregate[:train_boundary])
    node_scaler = StandardScaler().fit(load_values[:train_boundary])
    aggregate_scaled = target_scaler.transform(aggregate).astype(np.float32, copy=False)
    load_scaled = node_scaler.transform(load_values).astype(np.float32, copy=False)
    loaders = {}
    for phase, indices in split_indices.items():
        dataset = UCIELDWindowDataset(
            load_scaled, aggregate_scaled, timestamps, indices, seq_len, pred_len,
        )
        loaders[phase] = DataLoader(
            dataset, batch_size=batch_size, shuffle=(phase == 'train'),
            drop_last=(phase == 'train'), num_workers=cfg.get('num_workers', 0),
            pin_memory=torch.cuda.is_available(),
        )
    return loaders['train'], loaders['val'], loaders['test'], target_scaler


def create_dataloaders(dataset_name, config=None, batch_size=None, train_ratio=None, val_ratio=None):
    """Create canonical dataloaders for all nine benchmark datasets."""
    if config is None:
        config = load_config()

    cfg = get_dataset_config(config, dataset_name)
    train_cfg = config['training']['default']
    if batch_size is not None:
        cfg = dict(cfg)
        cfg['batch_size'] = batch_size
    if train_ratio is None:
        train_ratio = train_cfg['train_ratio']
    if val_ratio is None:
        val_ratio = train_cfg['val_ratio']
    return create_canonical_dataloaders(
        dataset_name,
        cfg,
        processed_dir=config['project']['processed_data_dir'],
        train_ratio=train_ratio,
        val_ratio=val_ratio,
    )
