<h1 align="center">
MMLF: A Multi-Scale Multi-View Collaborative Modeling Framework for Short-Term Load Forecasting
</h1>
<p align="center">
<img src="https://img.shields.io/badge/OS-Ubuntu22.4-blue" />
<img src="https://img.shields.io/badge/Python-3.13-red" />
<img src="https://img.shields.io/badge/PyTorch-2.0+-orange" />
<img src="https://img.shields.io/badge/License-MIT-green" />
<img src="https://img.shields.io/badge/Release-1.0-blue" />
</p>

<p align="justify">
短期负荷预测是电力系统运行和规划中的关键任务。准确的负荷预测能够帮助电力公司优化发电调度、降低运营成本、提高能源利用效率。然而，传统的预测方法往往只考虑单一视角的信息，难以捕捉负荷的复杂动态特征。为此，我们提出了 MMLF（Multi-Scale Multi-View Collaborative Framework）框架，该框架采用多视角协同建模的方式，通过融合时间动态、外部因素、空间聚合和语义不确定等多种视角的信息，实现准确的电力负荷预测。
</p>

<p align="center">
<img src="./doc/fig/MMLF.jpg" width=100%/> <br>
<b>Figure 1.</b> MMLF 框架结构图
</p>

## Conda Environment Setup

```shell
cd src
conda create --name mmlf --file ./requirements.txt
conda activate mmlf
```

## Datasets

Here is the introduction to GEFCom2012 and PJM datasets:

### **GEFCom2012 Dataset**

- **Full Name**: GEFCom2012 Global Energy Forecasting Competition Load Dataset
- **Source**: [Kaggle GEFCom2012](https://www.kaggle.com/competitions/global-energy-forecasting-competition-2012-load-forecasting/data)
- **Contents**: 包含20个区域的负荷历史数据、温度数据、节假日信息等，是电力负荷预测领域的经典基准数据集。

### **PJM Dataset**

- **Full Name**: PJM Interconnection Hourly Load Dataset
- **Source**: [PJM Official Data](https://dataminer2.pjm.com/feed/load_hrly_ftr/definition)
- **Contents**: 包含美国PJM互联电网12个区域的小时负荷数据，涵盖多个州的电力消费情况。

### **Data Placement**

将下载的数据集放置到以下目录：

```
src/data/raw/
├── GEFCOM2012_Data/
│   ├── Load/
│   │   ├── Load_history.csv
│   │   ├── temperature_history.csv
│   │   └── Holiday_List.csv
│   └── Wind/
└── PJM_Hourly_Load_Dataset/
    ├── AEP_hourly.csv
    ├── COMED_hourly.csv
    └── ...
```

## Train

```bash
cd src
# 训练 GEFCom2012 数据集
python train.py --dataset gefcom2012

# 训练 PJM 数据集
python train.py --dataset pjm
```

训练完成后输出：

```
experiments/checkpoints/
└── mmlf_{dataset}_best.pth      # 最佳模型检查点

experiments/logs/
├── {dataset}_metrics_{timestamp}.csv   # 训练指标记录
└── {dataset}_train_{timestamp}.log     # 训练日志
```

## Test

```bash
cd src
# 测试 GEFCom2012 数据集
python test.py --dataset gefcom2012

# 测试 PJM 数据集
python test.py --dataset pjm
```

测试完成后输出：

```
experiments/results/
└── {dataset}_results.npy        # 预测结果数据

experiments/figures/test/
├── {dataset}_prediction_comparison.png   # 预测对比图
└── {dataset}_error_distribution.png      # 误差分布图
```

## 训练日志可视化

```bash
cd src
# 可视化最新的训练日志
python plot_training_logs.py

# 可视化指定数据集的训练日志
python plot_training_logs.py --dataset gefcom2012
```

可视化完成后输出：

```
experiments/figures/training/
├── {dataset}_loss_curve.png          # Loss 曲线图
├── {dataset}_lr_curve.png            # 学习率曲线图
├── {dataset}_training_overview.png   # 综合训练图
└── {dataset}_loss_log_scale.png      # 对数尺度 Loss 图
```

### GEFCom2012 综合训练图

<p align="center">
<img src="./src/experiments/figures/training/gefcom2012_training_overview.png" width=100%/> <br>
<b>Figure 2.</b> GEFCom2012 数据集训练过程
</p>

### PJM 综合训练图

<p align="center">
<img src="./src/experiments/figures/training/pjm_training_overview.png" width=100%/> <br>
<b>Figure 3.</b> PJM 数据集训练过程
</p>

## Prediction Results

### GEFCom2012 Dataset

<p align="center">
<img src="./src/experiments/figures/test/gefcom2012_prediction_comparison.png" width=100%/> <br>
<b>Figure 4.</b> GEFCom2012 预测对比图
</p>

<p align="center">
<img src="./src/experiments/figures/test/gefcom2012_error_distribution.png" width=80%/> <br>
<b>Figure 5.</b> GEFCom2012 误差分布图
</p>

### PJM Dataset

<p align="center">
<img src="./src/experiments/figures/test/pjm_prediction_comparison.png" width=100%/> <br>
<b>Figure 6.</b> PJM 预测对比图
</p>

<p align="center">
<img src="./src/experiments/figures/test/pjm_error_distribution.png" width=80%/> <br>
<b>Figure 7.</b> PJM 误差分布图
</p>

## Performance Benchmark

| 数据集 | MAE | RMSE | MAPE | R² | CORR |
|--------|-----|------|------|-----|------|
| PJM | ~567 | ~766 | 3.76% | 0.887 | 0.935 |
| GEFCom2012 | ~1861 | ~2587 | 9.92% | 0.741 | 0.868 |
