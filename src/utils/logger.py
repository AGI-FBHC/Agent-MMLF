
import os
import logging
from datetime import datetime


def setup_logger(name, log_file=None, level=logging.INFO):
    """设置日志记录器"""
    logger = logging.getLogger(name)
    logger.setLevel(level)
    
    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)
    
    if log_file:
        file_handler = logging.FileHandler(log_file, encoding='utf-8')
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
    
    return logger


class TrainingLogger:
    """训练过程日志记录器"""
    
    def __init__(self, log_dir, dataset_name):
        self.log_dir = log_dir
        self.dataset_name = dataset_name
        
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        self.log_file = os.path.join(log_dir, f'{dataset_name}_train_{timestamp}.log')
        self.csv_file = os.path.join(log_dir, f'{dataset_name}_metrics_{timestamp}.csv')
        
        os.makedirs(log_dir, exist_ok=True)
        
        self.logger = setup_logger(f'train_{dataset_name}', self.log_file)
        
        self.metrics_history = {
            'epoch': [],
            'train_loss': [],
            'val_loss': [],
            'lr': []
        }
        
        self._write_csv_header()
    
    def _write_csv_header(self):
        with open(self.csv_file, 'w') as f:
            f.write('epoch,train_loss,val_loss,lr\n')
    
    def log_epoch(self, epoch, train_loss, val_loss, lr):
        self.metrics_history['epoch'].append(epoch)
        self.metrics_history['train_loss'].append(train_loss)
        self.metrics_history['val_loss'].append(val_loss)
        self.metrics_history['lr'].append(lr)
        
        self.logger.info(
            f'Epoch {epoch:3d} | Train Loss: {train_loss:.4f} | '
            f'Val Loss: {val_loss:.4f} | LR: {lr:.6f}'
        )
        
        with open(self.csv_file, 'a') as f:
            f.write(f'{epoch},{train_loss:.6f},{val_loss:.6f},{lr:.8f}\n')
    
    def log_best_model(self, epoch, val_loss):
        self.logger.info(f'Best model saved at epoch {epoch} with val_loss: {val_loss:.4f}')
    
    def log_early_stopping(self, epoch):
        self.logger.info(f'Early stopping triggered at epoch {epoch}')
    
    def log_training_start(self, config):
        self.logger.info('='*60)
        self.logger.info(f'Training started for {self.dataset_name}')
        self.logger.info(f'Config: {config}')
        self.logger.info('='*60)
    
    def log_training_end(self, best_epoch, best_loss):
        self.logger.info('='*60)
        self.logger.info(f'Training completed for {self.dataset_name}')
        self.logger.info(f'Best epoch: {best_epoch}, Best val_loss: {best_loss:.4f}')
        self.logger.info('='*60)
    
    def get_metrics_history(self):
        return self.metrics_history
