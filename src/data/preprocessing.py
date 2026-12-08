
import os
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler

try:
    from ..utils.metrics import pearson_correlation
except ModuleNotFoundError:
    from ..utils.metrics import pearson_correlation


# ==========================================
# GEFCom2012 数据处理器
# ==========================================
def load_and_merge_gefcom(raw_dir, zones=None, stations=None):
    """读取 GEFCom2012 宽表数据，支持多区域多气象站"""
    if zones is None:
        zones = list(range(1, 21))
    if stations is None:
        stations = list(range(1, 12))

    load_path = os.path.join(raw_dir, 'Load', 'Load_history.csv')
    temp_path = os.path.join(raw_dir, 'Load', 'temperature_history.csv')
    holiday_path = os.path.join(raw_dir, 'Load', 'Holiday_List.csv')

    df_load = pd.read_csv(load_path, encoding='gbk')
    df_load = df_load.replace({',': ''}, regex=True)
    df_load = df_load[df_load['zone_id'].isin(zones)].copy()

    hour_cols = [f'h{i}' for i in range(1, 25)]

    df_load_melt = pd.melt(
        df_load,
        id_vars=['zone_id', 'year', 'month', 'day'],
        value_vars=hour_cols,
        var_name='hour',
        value_name='load'
    )
    df_load_melt['hour'] = df_load_melt['hour'].str.replace('h', '').astype(int) - 1
    df_load_melt['timestamp'] = pd.to_datetime(df_load_melt[['year', 'month', 'day', 'hour']])
    df_load_melt['load'] = pd.to_numeric(df_load_melt['load'], errors='coerce')

    df_pivot = df_load_melt.pivot_table(index='timestamp', columns='zone_id', values='load', aggfunc='first').reset_index()
    df_pivot.columns = ['timestamp'] + [int(col) if str(col).isdigit() else col for col in df_pivot.columns[1:]]
    # Never back-fill with future observations: it leaks validation/test values
    # into earlier timestamps. Short forward fills are explicit and residual
    # incomplete rows are excluded.
    df_pivot = df_pivot.sort_values('timestamp').ffill(limit=4).dropna(subset=[c for c in df_pivot.columns if c != 'timestamp'])

    has_temperature = os.path.exists(temp_path)
    temp_map = {}
    if has_temperature:
        df_temp = pd.read_csv(temp_path)
        df_temp = df_temp[df_temp['station_id'].isin(stations)].copy()

        df_temp_melt = pd.melt(
            df_temp,
            id_vars=['station_id', 'year', 'month', 'day'],
            value_vars=hour_cols,
            var_name='hour',
            value_name='temperature'
        )
        df_temp_melt['hour'] = df_temp_melt['hour'].str.replace('h', '').astype(int) - 1
        df_temp_melt['timestamp'] = pd.to_datetime(df_temp_melt[['year', 'month', 'day', 'hour']])
        df_temp_melt['temperature'] = pd.to_numeric(df_temp_melt['temperature'], errors='coerce')

        df_temp_pivot = df_temp_melt.pivot_table(index='timestamp', columns='station_id', values='temperature', aggfunc='first').reset_index()
        df_temp_pivot = df_temp_pivot.sort_values('timestamp').ffill(limit=4)

        for station_id in stations:
            if station_id in df_temp_pivot.columns:
                temp_map[station_id] = df_temp_pivot.set_index('timestamp')[station_id].to_dict()

    df_pivot['hour_of_day'] = df_pivot['timestamp'].dt.hour
    df_pivot['day_of_week'] = df_pivot['timestamp'].dt.dayofweek

    df_holiday = pd.read_csv(holiday_path, encoding='gbk')
    holiday_dates = set()

    for col in df_holiday.columns[1:]:
        year = int(col)
        for date_str in df_holiday[col].dropna():
            date_str = str(date_str).strip()
            try:
                dt = pd.to_datetime(date_str)
                holiday_dates.add(dt.date())
            except:
                try:
                    if ',' in date_str:
                        date_part = date_str.split(',', 1)[1].strip()
                        dt = pd.to_datetime(f'{date_part}, {year}', format='%B %d, %Y')
                        holiday_dates.add(dt.date())
                except:
                    pass

    df_pivot['is_holiday'] = df_pivot['timestamp'].dt.date.isin(holiday_dates).astype(int)

    if temp_map and 1 in temp_map:
        df_pivot['temperature'] = df_pivot['timestamp'].map(temp_map[1])
    else:
        df_pivot['temperature'] = 0.0

    return df_pivot


# ==========================================
# PJM 数据处理器
# ==========================================
def load_and_merge_pjm(raw_dir, regions=None):
    """读取 PJM 多区域负荷数据"""
    if regions is None:
        regions = ['AEP', 'COMED', 'DAYTON', 'DEOK', 'DOM', 'DUQ', 'EKPC', 'FE', 'NI', 'PJME', 'PJMW']

    df_list = []

    for region in regions:
        file_path = os.path.join(raw_dir, f'{region}_hourly.csv')
        if not os.path.exists(file_path):
            continue

        df = pd.read_csv(file_path)
        df.columns = ['timestamp', 'load']
        df['timestamp'] = pd.to_datetime(df['timestamp'])
        df['region'] = region
        df_list.append(df)

    df_all = pd.concat(df_list, axis=0)

    df_all = df_all.drop_duplicates(subset=['timestamp', 'region'])

    df_pivot = df_all.pivot_table(index='timestamp', columns='region', values='load', aggfunc='first').reset_index()
    df_pivot = df_pivot.sort_values('timestamp').ffill(limit=4).dropna(subset=[c for c in df_pivot.columns if c != 'timestamp'])

    df_pivot['hour_of_day'] = df_pivot['timestamp'].dt.hour
    df_pivot['day_of_week'] = df_pivot['timestamp'].dt.dayofweek
    df_pivot['month_of_year'] = df_pivot['timestamp'].dt.month
    df_pivot['is_weekend'] = (df_pivot['timestamp'].dt.dayofweek >= 5).astype(int)
    df_pivot['is_holiday'] = 0

    return df_pivot


def create_sliding_windows_gefcom(df, seq_len, pred_len, zones=None, main_zone=1, stations=None, main_station=1, scaler_fit_end=None):
    """构建 GEFCom2012 多视角特征及滑动窗口样本（包含空间视角）"""
    if zones is None:
        zones = list(range(1, 21))

    load_cols = []
    for z in zones:
        if z in df.columns:
            load_cols.append(z)
        elif str(z) in df.columns:
            load_cols.append(str(z))

    if not load_cols:
        raise ValueError("No load columns found in DataFrame!")

    load_values = df[load_cols].values

    if 'temperature' in df.columns:
        temp_values = df['temperature'].values.reshape(-1, 1)
    else:
        temp_values = np.zeros((len(df), 1))

    exog_values = df[['hour_of_day', 'day_of_week', 'is_holiday']].values
    exog_values = np.concatenate([temp_values, exog_values], axis=1)

    scaler_load = StandardScaler()
    fit_end = scaler_fit_end or len(load_values)
    scaler_load.fit(load_values[:fit_end])
    load_scaled = scaler_load.transform(load_values)

    main_zone_idx = 0
    if main_zone in load_cols:
        main_zone_idx = load_cols.index(main_zone)
    elif str(main_zone) in load_cols:
        main_zone_idx = load_cols.index(str(main_zone))

    single_region_scaler = SingleRegionScaler(scaler_load, main_zone_idx)

    num_nodes = len(load_cols)

    X_history, X_exog, Y_target, X_spatial, X_semantic = [], [], [], [], []

    for i in range(len(df) - seq_len - pred_len + 1):
        hist_seq = load_scaled[i : i + seq_len]

        X_history.append(hist_seq[:, main_zone_idx:main_zone_idx+1])

        X_exog.append(exog_values[i : i + seq_len])

        Y_target.append(load_scaled[i + seq_len : i + seq_len + pred_len, main_zone_idx:main_zone_idx+1])

        spatial_data = hist_seq.T.reshape(num_nodes, seq_len, 1)
        X_spatial.append(spatial_data)

    return (np.array(X_history), np.array(X_exog), np.array(Y_target),
            np.array(X_spatial), None, single_region_scaler)


class SingleRegionScaler:
    """针对多区域数据的单区域反归一化包装器"""
    def __init__(self, full_scaler, main_region_idx=0):
        self.full_scaler = full_scaler
        self.main_region_idx = main_region_idx

    def inverse_transform(self, X):
        """只反归一化主区域的数据"""
        if len(X.shape) == 2:
            num_samples = X.shape[0]
            pred_len = 1
            X_reshaped = X.reshape(num_samples, 1, 1)
        elif len(X.shape) == 3:
            num_samples, pred_len, _ = X.shape
            X_reshaped = X
        else:
            raise ValueError(f"Unexpected shape: {X.shape}")

        X_full = np.zeros((num_samples * pred_len, self.full_scaler.scale_.shape[0]))
        X_full[:, self.main_region_idx] = X_reshaped.reshape(-1)

        X_inv_full = self.full_scaler.inverse_transform(X_full)

        result = X_inv_full[:, self.main_region_idx:self.main_region_idx+1]

        if len(X.shape) == 2:
            return result
        else:
            return result.reshape(num_samples, pred_len, 1)


def create_sliding_windows_pjm(df, seq_len, pred_len, regions, scaler_fit_end=None):
    """构建 PJM 多视角特征及滑动窗口样本（包含空间视角）"""
    load_cols = [col for col in regions if col in df.columns]
    load_values = df[load_cols].values

    exog_values = df[['hour_of_day', 'day_of_week', 'month_of_year', 'is_weekend', 'is_holiday']].values

    scaler_load = StandardScaler()
    fit_end = scaler_fit_end or len(load_values)
    scaler_load.fit(load_values[:fit_end])
    load_scaled = scaler_load.transform(load_values)

    main_region_idx = 0
    single_region_scaler = SingleRegionScaler(scaler_load, main_region_idx)

    num_nodes = len(load_cols)

    X_history, X_exog, Y_target, X_spatial, X_semantic = [], [], [], [], []

    for i in range(len(df) - seq_len - pred_len + 1):
        hist_seq = load_scaled[i : i + seq_len]

        X_history.append(hist_seq[:, main_region_idx:main_region_idx+1])

        X_exog.append(exog_values[i : i + seq_len])

        Y_target.append(load_scaled[i + seq_len : i + seq_len + pred_len, main_region_idx:main_region_idx+1])

        spatial_data = hist_seq.T.reshape(num_nodes, seq_len, 1)
        X_spatial.append(spatial_data)

    return (np.array(X_history), np.array(X_exog), np.array(Y_target),
            np.array(X_spatial), None, single_region_scaler)


def compute_pjm_adjacency_matrix(df, regions):
    """计算 PJM 区域间的相关性邻接矩阵"""
    load_cols = [col for col in regions if col in df.columns]
    load_data = df[load_cols].values

    corr_matrix = np.empty((len(load_cols), len(load_cols)), dtype=np.float64)
    for left in range(len(load_cols)):
        for right in range(left, len(load_cols)):
            value = pearson_correlation(load_data[:, left], load_data[:, right])
            corr_matrix[left, right] = corr_matrix[right, left] = value

    adj_matrix = (corr_matrix >= 0.5).astype(float)
    np.fill_diagonal(adj_matrix, 1.0)

    return adj_matrix


# ==========================================
# 统一接口
# ==========================================
def get_data_processor(dataset_name):
    """根据数据集名称获取对应的处理器"""
    processors = {
        'gefcom': {
            'load': load_and_merge_gefcom,
            'window': create_sliding_windows_gefcom
        },
        'pjm': {
            'load': load_and_merge_pjm,
            'window': create_sliding_windows_pjm
        }
    }
    if dataset_name not in processors:
        raise KeyError(f"Unknown processor {dataset_name!r}; available={sorted(processors)}")
    return processors[dataset_name]


def get_dataset_data(dataset_name, raw_dir, seq_len, pred_len, **kwargs):
    """统一的数据获取接口"""
    processor = get_data_processor(dataset_name)

    if dataset_name == 'pjm':
        regions = kwargs.get('regions', ['AEP', 'COMED', 'DAYTON', 'DEOK', 'DOM', 'DUQ', 'EKPC', 'FE', 'NI', 'PJME', 'PJMW'])
        df = processor['load'](raw_dir, regions=regions)
        fit_end = int(len(df) * kwargs.get('scaler_fit_ratio', 0.8))
        return processor['window'](df, seq_len, pred_len, regions=regions, scaler_fit_end=fit_end)
    elif dataset_name == 'gefcom':
        zones = kwargs.get('zones', [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20])
        main_zone = kwargs.get('main_zone', 1)
        stations = kwargs.get('stations', [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11])
        main_station = kwargs.get('main_station', 1)
        df = processor['load'](raw_dir, zones=zones, stations=stations)
        fit_end = int(len(df) * kwargs.get('scaler_fit_ratio', 0.8))
        return processor['window'](df, seq_len, pred_len, zones=zones, main_zone=main_zone, stations=stations, main_station=main_station, scaler_fit_end=fit_end)
    else:
        df = processor['load'](raw_dir)
        return processor['window'](df, seq_len, pred_len)
