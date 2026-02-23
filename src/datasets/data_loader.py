
import torch
from torch.utils.data import Dataset, DataLoader
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from configs import get_dataset_config, load_config
from datasets.preprocessing import get_dataset_data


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


def create_dataloaders(dataset_name, config=None, batch_size=None, train_ratio=None, val_ratio=None):
    """
    统一的 DataLoader 创建接口
    
    Args:
        dataset_name: 数据集名称 ('gefcom2012' 或 'pjm')
        config: 配置字典（可选，默认从文件加载）
        batch_size: 批量大小（可选，从配置读取）
        train_ratio: 训练集比例（可选，从配置读取）
        val_ratio: 验证集比例（可选，从配置读取）
    
    Returns:
        train_loader, val_loader, test_loader, scaler_load
    """
    if config is None:
        config = load_config()
    
    cfg = get_dataset_config(config, dataset_name)
    train_cfg = config['training']['default']
    
    if batch_size is None:
        batch_size = cfg['batch_size']
    if train_ratio is None:
        train_ratio = train_cfg['train_ratio']
    if val_ratio is None:
        val_ratio = train_cfg['val_ratio']
    
    processor_name = cfg['processor']
    seq_len = cfg['seq_len']
    pred_len = cfg['pred_len']
    spatial_nodes = cfg['spatial_nodes']
    
    kwargs = {}
    if dataset_name == 'pjm':
        kwargs['regions'] = cfg['regions']
    elif processor_name == 'gefcom':
        if 'zones' in cfg:
            kwargs['zones'] = cfg['zones']
        if 'main_zone' in cfg:
            kwargs['main_zone'] = cfg['main_zone']
        if 'stations' in cfg:
            kwargs['stations'] = cfg['stations']
        if 'main_station' in cfg:
            kwargs['main_station'] = cfg['main_station']
    
    X_hist, X_exog, Y_target, X_spatial, X_semantic, scaler_load = get_dataset_data(
        processor_name, 
        raw_dir=cfg['data_dir'],
        seq_len=seq_len,
        pred_len=pred_len,
        **kwargs
    )
    
    total_samples = len(X_hist)
    train_end = int(total_samples * train_ratio)
    val_end = train_end + int(total_samples * val_ratio)
    
    splits = {
        'train': (0, train_end),
        'val': (train_end, val_end),
        'test': (val_end, total_samples)
    }
    
    loaders = {}
    for phase, (start, end) in splits.items():
        dataset = MMLFDataset(
            X_hist[start:end], 
            X_exog[start:end], 
            Y_target[start:end],
            X_spatial[start:end] if X_spatial is not None else None,
            X_semantic[start:end] if X_semantic is not None else None,
            max_nodes=spatial_nodes,
            seq_len=seq_len
        )
        shuffle = True if phase == 'train' else False
        loaders[phase] = DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, drop_last=True)
        
    return loaders['train'], loaders['val'], loaders['test'], scaler_load

