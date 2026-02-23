# PJM Hourly Load Dataset

## 概述

本数据集包含美国PJM（Pennsylvania-New Jersey-Maryland）互联电网区域12个电力公司的小时级电力负荷数据。PJM是美国最大的区域输电组织（RTO）之一，服务于美国东部13个州和哥伦比亚特区。

## 数据来源

- Kaggle: [Hourly Energy Consumption](https://www.kaggle.com/datasets/robikscube/hourly-energy-consumption)

## 文件结构

```
4. PJM Hourly Load Dataset/
├── AEP_hourly.csv              # American Electric Power
├── COMED_hourly.csv            # Commonwealth Edison
├── DAYTON_hourly.csv           # Dayton Power & Light
├── DEOK_hourly.csv             # Duke Energy Ohio
├── DOM_hourly.csv              # Dominion Virginia Power
├── DUQ_hourly.csv              # Duquesne Light Company
├── EKPC_hourly.csv             # East Kentucky Power Cooperative
├── FE_hourly.csv               # First Energy
├── NI_hourly.csv               # Northern Illinois
├── PJME_hourly.csv             # PJM East
├── PJMW_hourly.csv             # PJM West
├── PJM_Load_hourly.csv         # PJM Overall Load (历史合并数据)
├── pjm_hourly_est.csv          # 所有区域合并数据
├── est_hourly.paruqet          # 合并数据的parquet格式
├── link.txt                    # 数据源链接
└── README.md                   # 本文档
```

## 各区域数据说明

| 区域代码 | 电力公司名称 | 覆盖时间范围 | 典型负荷范围(MW) | 数据量 |
|---------|------------|------------|---------------|--------|
| **AEP** | American Electric Power | 2004-10-2018 | 12,000-16,000 | ~120,000 |
| **COMED** | Commonwealth Edison | 2011-01-2018 | 8,000-12,000 | ~66,000 |
| **DAYTON** | Dayton Power & Light | 2004-10-2018 | 1,400-2,000 | ~120,000 |
| **DEOK** | Duke Energy Ohio | 2012-01-2018 | 2,800-3,500 | ~57,000 |
| **DOM** | Dominion Virginia Power | 2005-01-2018 | 9,000-11,000 | ~116,000 |
| **DUQ** | Duquesne Light Company | 2005-01-2018 | 1,300-1,800 | ~116,000 |
| **EKPC** | East Kentucky Power Cooperative | 2013-01-2018 | 1,600-2,200 | ~45,000 |
| **FE** | First Energy | 2011-01-2018 | 5,600-7,800 | ~66,000 |
| **NI** | Northern Illinois | 2004-10-2018 | 8,000-11,500 | ~120,000 |
| **PJME** | PJM East | 2002-01-2018 | 24,000-37,000 | ~145,000 |
| **PJMW** | PJM West | 2002-01-2018 | 4,800-6,000 | ~145,000 |
| **PJM_Load** | PJM Overall | 1998-12-2001 | 23,000-39,000 | ~26,000 |

## 数据格式

### 单区域CSV格式

每个单区域文件包含两列：

```csv
Datetime,{区域}_MW
2004-12-31 01:00:00,13478.0
2004-12-31 02:00:00,12865.0
...
```

- **Datetime**: 时间戳（小时级）
- **{区域}_MW**: 该区域该小时的电力负荷（单位：兆瓦 MW）

### 合并CSV格式 (pjm_hourly_est.csv)

将所有12个区域的数据按时间对齐合并：

```csv
Datetime,AEP,COMED,DAYTON,DEOK,DOM,DUQ,EKPC,FE,NI,PJME,PJMW,PJM_Load
1998-12-31 01:00:00,,,,,,,,,,,,29309.0
...
```

## 数据特点

### 1. 时间特征
- **时间粒度**: 1小时
- **时间跨度**: 1998-2018年（最长20年）
- **覆盖模式**: 完整的年周期、周周期、日周期
- **时区**: 北美东部时间（EST/EDT）

### 2. 空间特征
- **12个独立区域**: 覆盖美国东部13个州
- **规模差异巨大**: 
  - 最大: PJME (24,000-37,000 MW)
  - 最小: DAYTON (1,400-2,000 MW)
  - 比例约为18:1

### 3. 负荷模式特征
- **日周期**: 典型的双峰模式（早高峰、晚高峰）
- **周周期**: 工作日负荷明显高于周末
- **年周期**: 冬季和夏季为用电高峰期（空调、供暖）
- **趋势性**: 部分区域有长期增长趋势

## 与VIM框架的对应关系

### 时间视角 (Temporal View) ⭐⭐⭐⭐⭐
- **适用度**: 极高
- **可用特征**:
  - 小时级序列（16年数据）
  - 完整的日、周、年周期性
  - TCN + FFT特征提取
  - 趋势性分析

### 空间视角 (Spatial View) ⭐⭐⭐⭐⭐
- **适用度**: 极高
- **可用特征**:
  - 12个天然的地理区域节点
  - 可构造区域间空间关联图
  - GCN图神经网络建模
  - 区域间负荷相关性分析

### 语义视角 (Semantic View) ⭐⭐⭐
- **适用度**: 中等
- **可用特征**:
  - 12个区域名称的语义含义
  - 可构造区域类型编码
  - 电力公司属性标签

### 外生变量视角 (Exogenous View) ⭐⭐
- **适用度**: 较低（需额外补充）
- **可用特征**:
  - 从时间戳提取: 小时、日、周几、月份、季节
  - 需补充: 节假日、天气、温度等外部数据

## 推荐使用场景

1. **时间序列预测**: 单区域或多区域联合负荷预测
2. **空间建模**: 多区域负荷的空间相关性分析
3. **多任务学习**: 同时预测12个区域的负荷
4. **迁移学习**: 在规模相近区域间迁移知识
5. **异常检测**: 识别异常用电模式

## 数据预处理建议

### 1. 缺失值处理
```python
# 短期缺失(<24小时): 线性插值
# 长期缺失: 同区域同周几同时段历史均值填充
```

### 2. 归一化
- **按区域分别归一化**: 保留区域间尺度差异用于空间视角
- **建议**: 使用MinMaxScaler或StandardScaler

### 3. 时间特征工程
```python
# 提取特征
- hour_of_day (0-23)
- day_of_week (0-6)
- month_of_year (1-12)
- is_weekend (0/1)
- is_holiday (需补充节假日数据)
```

### 4. 空间邻接矩阵构造
```python
# 基于地理距离或负荷相关性构造邻接矩阵
adj_matrix = compute_correlation_matrix(load_data)
```

## 引用

如使用本数据集，请引用Kaggle原始来源：
```
https://www.kaggle.com/datasets/robikscube/hourly-energy-consumption
```
