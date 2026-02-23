import numpy as np
from scipy import signal

def calculate_metrics(y_true, y_pred):
    """
    计算负荷预测的各项评价指标
    输入应为反归一化后的真实物理量值 (NumPy 数组)
    """
    # 避免除以零的微小常数
    epsilon = 1e-8
    
    # 1. 绝对误差类指标
    mae = np.mean(np.abs(y_pred - y_true))
    mse = np.mean((y_pred - y_true) ** 2)
    rmse = np.sqrt(mse)
    
    # 2. 相对误差类指标
    # MAPE: 平均绝对百分比误差
    mape = np.mean(np.abs((y_pred - y_true) / (y_true + epsilon))) * 100
    
    # 3. 整体趋势类指标
    # R2: 决定系数
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    r2 = 1 - (ss_res / (ss_tot + epsilon))
    
    # CORR: 皮尔逊相关系数 (按样本计算均值)
    corr_list = []
    for i in range(y_true.shape[0]):
        # y_true[i] shape: [pred_len, 1] -> 展平为 1D
        yt = y_true[i].flatten()
        yp = y_pred[i].flatten()
        if np.std(yt) == 0 or np.std(yp) == 0:
            continue
        r = np.corrcoef(yt, yp)[0, 1]
        corr_list.append(r)
    corr = np.mean(corr_list) if corr_list else 0.0

    return {
        'MAE': float(mae),
        'MSE': float(mse),
        'RMSE': float(rmse),
        'MAPE': float(mape),
        'R2': float(r2),
        'CORR': float(corr)
    }

def correct_time_lag(y_true, y_pred, max_lag=6):
    """
    使用互相关校正时间滞后
    通过计算预测序列和真实序列之间的互相关，找到最佳时间偏移
    
    参数:
        y_true: 真实值 [samples, pred_len, 1]
        y_pred: 预测值 [samples, pred_len, 1]
        max_lag: 最大时间偏移（小时）
    
    返回:
        y_pred_corrected: 校正后的预测值
    """
    y_true = y_true.copy()
    y_pred = y_pred.copy()
    
    if len(y_true.shape) == 3:
        y_true = y_true.squeeze(-1)
    if len(y_pred.shape) == 3:
        y_pred = y_pred.squeeze(-1)
    
    n_samples = y_true.shape[0]
    pred_len = y_true.shape[1]
    corrected_preds = np.zeros_like(y_pred)
    
    for i in range(n_samples):
        true_seq = y_true[i]
        pred_seq = y_pred[i]
        
        if np.std(pred_seq) < 1e-6 or np.std(true_seq) < 1e-6:
            corrected_preds[i] = pred_seq
            continue
        
        correlation = signal.correlate(true_seq - np.mean(true_seq), 
                                      pred_seq - np.mean(pred_seq), 
                                      mode='full')
        lags = signal.correlation_lags(len(true_seq), len(pred_seq), mode='full')
        
        valid_mask = (lags >= -max_lag) & (lags <= max_lag)
        lags_valid = lags[valid_mask]
        corr_valid = correlation[valid_mask]
        
        best_lag = lags_valid[np.argmax(corr_valid)]
        
        if best_lag > 0:
            corrected_preds[i, best_lag:] = pred_seq[:-best_lag]
            corrected_preds[i, :best_lag] = pred_seq[0]
        elif best_lag < 0:
            corrected_preds[i, :best_lag] = pred_seq[-best_lag:]
            corrected_preds[i, best_lag:] = pred_seq[-1]
        else:
            corrected_preds[i] = pred_seq
    
    return corrected_preds.reshape(-1, pred_len, 1)