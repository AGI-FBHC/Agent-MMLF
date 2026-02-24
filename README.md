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

以下是各数据集的介绍：


### **UCI Electricity Load Diagrams**

- **Full Name**: UCI Electricity Load Diagrams Dataset
- **Source**: [UCI Machine Learning Repository](https://archive.ics.uci.edu/ml/datasets/ElectricityLoadDiagrams20112014)
- **Contents**: 该数据集来源于UCI Machine Learning Repository,包含葡萄牙境内370个独立用户在2011-2014年期间的15分钟级用电负荷数据,构成多用户并行时间序列,不包含显式气象外生变量,主要反映用户用电行为的周期性与异质性,常用于短期负荷预测、用户聚类、多用户联合建模,适合评估模型在高时间分辨率、多主体场景下的建模能力。

### **Pecan Street Dataport**

- **Full Name**: Pecan Street Dataport - High-Resolution Electricity Data
- **Source**: [Pecan Street Dataport](https://www.pecanstreet.org/dataport/)
- **Contents**: 该数据集由美国Pecan Street Inc.提供,涵盖多个州住宅用户的真实用电数据,支持分钟级、15分钟级、小时级时间粒度,包含用户总负荷及分设备负荷信息,并在部分场景下提供气象数据和建筑元数据,具有高度真实且细粒度的用户用电特征,广泛应用于用户级负荷预测、多变量建模及需求响应研究,适合评估模型在复杂用户侧场景下的预测性能。

### **Ausgrid Smart Meter Dataset**

- **Full Name**: Ausgrid Solar Home Electricity Data
- **Source**: [Ausgrid Open Data](https://www.ausgrid.com.au/Industry/Our-Research/Data-to-share/Solar-home-electricity-data)
- **Contents**: 该数据集来源于澳大利亚新南威尔士州电力公司,记录大量住宅用户的30分钟级智能电表数据,时间跨度长,具有明显的日周期、周周期、季节性特征,噪声与非平稳性较强,常用于用户级短期负荷预测、用电行为分析,适合检验模型在高噪声、强非平稳用户负荷场景下的鲁棒性。


### **Building Data Genome Project**

- **Full Name**: Building Data Genome Project Dataset
- **Source**: [Building Data Genome](https://buildingdata.energy.gov/)
- **Contents**: 一个大规模、真实世界的商业建筑能耗数据集,广泛用于建筑负载预测、跨建筑泛化研究。该数据集包含来自多气候区的建筑用电数据,其中BDG v1覆盖507栋商业建筑,BDG v2扩展至1,636栋建筑,数据时间分辨率为小时级,时间跨度达数年。除建筑总用电负载外,BDG还提供与时间戳严格对齐的气象数据以及建筑用途、面积、时区等元数据信息。由于其真实数据来源,较高的数据质量和良好的复现性,BDG已成为短期建筑负载预测、多建筑联合建模以及跨建筑泛化评估中最常用的基准数据集之一。

### **ASHRAE Great Energy Predictor**

- **Full Name**: ASHRAE Great Energy Predictor Dataset
- **Source**: [ASHRAE via Kaggle](https://www.kaggle.com/c/ashrae-energy-prediction)
- **Contents**: 由ASHRAE与Kaggle联合发布的建筑能耗预测基准数据集,旨在推动建筑负载建模、预测方法的发展。该数据集包含来自不同气候区和建筑类型的大量真实建筑能耗数据,涵盖用电、冷水、热水、蒸汽等多种负载形式,时间分辨率为小时级,并配套提供与时间戳对齐的气象数据。AGEP规模大、负载类型丰富、应用场景多样,已被广泛用于短期建筑负载预测、多变量建模及算法性能对比,是建筑能耗预测领域中最具代表性的公开基准数据集之一。

### **Building Energy Usage Dataset**

- **Full Name**: Building Energy Usage Dataset
- **Source**: [Open Energy Data](https://github.com)
- **Contents**: 一个面向大型商业与公共建筑能耗建模、负载预测的真实世界数据集,主要包含建筑级的用电负载时间序列,并通常配套提供与时间戳对齐的气象信息和时间特征。该数据集以非住宅建筑（如办公楼、教育建筑、商业建筑）为研究对象,数据时间分辨率多为小时级,能够反映建筑在不同时间段和外部环境条件下的实际用能变化。由于来源于真实运行场景,数据中包含一定程度的噪声和不确定性,因而常被用于建筑短期负载预测、模型鲁棒性评估以及能耗建模方法的对比实验,是大型建筑负载预测研究中具有代表性的公开数据集之一。


### **GEFCom2012 Load Dataset**

- **Full Name**: GEFCom2012 Global Energy Forecasting Competition Load Dataset
- **Source**: [Kaggle GEFCom2012](https://www.kaggle.com/competitions/global-energy-forecasting-competition-2012-load-forecasting/data)
- **Contents**: 全球负荷预测领域的经典基准之一,提供某区域的小时级负荷数据及对应气温信息,重点考察模型对负荷与气象因素耦合关系的建模能力,广泛用于短期与中期区域负荷预测研究,适合评估模型在多变量输入条件下的预测效果。

### **PJM Hourly Load Dataset**

- **Full Name**: PJM Interconnection Hourly Load Dataset
- **Source**: [Kaggle - Hourly Energy Consumption](https://www.kaggle.com/datasets/robikscube/hourly-energy-consumption)
- **Contents**: 该数据集由美国PJM Interconnection电力市场发布,包含13个子区域的小时级电力负荷数据,时间跨度长,季节性、周期性及节假日效应显著,真实反映大规模电网运行特征,广泛应用于区域级短期与中长期负荷预测,是电网级负荷预测研究中的重要基准。

### **ENTSO-E Transparency Platform Load Data)**

- **Full Name**: ENTSO-E Transparency Platform Load Data
- **Source**: [ENTSO-E Transparency Platform](https://transparency.entsoe.eu/)
- **Contents**: 该数据集由欧洲输电系统运营商协会（ENTSO-E）提供,覆盖多个欧洲国家和区域,支持15分钟或1小时时间粒度,包含实际负荷及日前预测负荷数据,具有权威性强、区域跨度大的特点,常用于跨国家负荷预测、区域泛化分析及多尺度时间序列建模研究。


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
# 可视化 PJM 数据集的训练日志
python plot_training_logs.py --dataset pjm
```

可视化完成后输出：

```
experiments/figures/training/
├── {dataset}_loss_curve.png          # Loss 曲线图
├── {dataset}_lr_curve.png            # 学习率曲线图
├── {dataset}_training_overview.png   # 综合训练图
└── {dataset}_loss_log_scale.png      # 对数尺度 Loss 图
```

### PJM 综合训练图

<p align="center">
<img src="./src/experiments/figures/training/pjm_training_overview.png" width=100%/> <br>
<b>Figure 2.</b> PJM 数据集训练过程
</p>


## Prediction Results

### PJM Dataset

<p align="center">
<img src="./src/experiments/figures/test/pjm_prediction_comparison.png" width=100%/> <br>
<b>Figure 3.</b> PJM 预测对比图
</p>


<p align="center">
<img src="./src/experiments/figures/test/pjm_error_distribution.png" width=80%/> <br>
<b>Figure 4.</b> PJM 误差分布图
</p>

