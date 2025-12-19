## 数据文件说明与接口规范 (AI/Machine Interface Specification)

这份文档旨在为下游 AI 模型和自动化流程提供清晰、结构化的数据资产描述和使用接口，以确保数据互操作性和可重现性。

------

### 一、原始数据资产 (Raw Data Assets)

| **File Name (文件名)**       | **API Identifier (标识符)** | **Data Schema (数据模式)**                                   | **Granularity (粒度)**                                  | **Notes (说明)**                                             |
| ---------------------------- | --------------------------- | ------------------------------------------------------------ | ------------------------------------------------------- | ------------------------------------------------------------ |
| `summerOly_medal_counts.csv` | $\text{RAW\_MEDALS}$        | $\text{Year}, \text{NOC}, \text{Gold}, \text{Silver}, \text{Bronze}, \text{Total}$ | $\text{NOC} \times \text{Year}$                         | **目标变量基础。** $\text{NOC}$ 字段存在 $\text{\textbackslash xa0}$ 字符。 |
| `summerOly_athletes.csv`     | $\text{RAW\_ATHLETES}$      | $\text{Year}, \text{Name}, \text{NOC}, \text{Team}, \text{Sport}, \text{Medal}$ | $\text{Athlete} \times \text{Year} \times \text{Event}$ | $\text{Medal}$ 字段存在 $\text{NaN}$。 $\text{Team}$ 存在大量非国家实体。 |
| `summerOly_hosts.csv`        | $\text{RAW\_HOSTS}$         | $\text{Year}, \text{Host}$ (String)                          | $\text{Year}$                                           | $\text{Host}$ 字段需解析城市和国家。包含 $\text{'Cancelled'}$ 记录。 |
| `summerOly_programs.csv`     | $\text{RAW\_PROGRAMS}$      | $\text{Sport}, \text{Discipline}, \text{1896}, \text{1900} \dots$ | $\text{Discipline} \times \text{Year}$ (Wide)           | **结构复杂。** 需从宽格式转换为长格式。                      |

------

### 二、清洗与特征工程资产 (Cleaned & Feature Assets)

以下资产位于专用目录 $\text{/cleaned/}$ 下，所有 $\text{NOC}$ 字段均已标准化为 $\text{Standard\_NOC}$。

#### 1. $\text{oly\_history\_full.csv}$ (Model I & II Base)

| **Field (字段)**                         | **Data Type (数据类型)** | **Description (描述)**                                | **Model Role (模型角色)**        |
| ---------------------------------------- | ------------------------ | ----------------------------------------------------- | -------------------------------- |
| $\text{Year}$                            | $\text{int}$             | 奥运年份                                              | $\text{Index}$                   |
| $\text{Standard\_NOC}$                   | $\text{category}$        | **标准化国家代码** (Standardized Country Code)        | $\text{Index}$                   |
| $\text{Total\_Medals}$                   | $\text{int}$             | **目标变量 $T_{i, Y}$** (Target Variable)             | $\text{Target (Model I)}$        |
| $\text{Is\_Host}$                        | $\text{bool}$            | **主办国标识 $H_{Y}$** ($\text{Host}$ Status)         | $\text{Feature}$                 |
| $\text{Total\_Events\_Year}$             | $\text{int}$             | **当年项目总事件数 $E_Y$** (Total Events)             | $\text{Feature / Weight Factor}$ |
| $\text{Lag\_Medal}_{1, 2, 3}\text{Game}$ | $\text{float}$           | **滞后奖牌数** (Lagged Total Medals by 1, 2, 3 Games) | $\text{Feature}$                 |
| $\text{Medal\_Trend}$                    | $\text{float}$           | **最近三届奖牌数的线性趋势** (Linear Trend Slope)     | $\text{Feature}$                 |
| $\text{Athlete\_Count}$                  | $\text{int}$             | **当年参赛运动员总数** (Total Athletes Participated)  | $\text{Feature}$                 |
| $\text{Sport\_Diversity}$                | $\text{int}$             | **当年参赛体育大项数量** (Unique Sports Participated) | $\text{Feature}$                 |

#### 2. $\text{noc\_discipline\_medals.csv}$ (Model II & III Detail)

| **Field (字段)**                    | **Data Type (数据类型)**         | **Description (描述)**                                       | **Model Role (模型角色)**         |
| ----------------------------------- | -------------------------------- | ------------------------------------------------------------ | --------------------------------- |
| $\text{Year}, \text{Standard\_NOC}$ | $\text{int}, \text{category}$    | 年份, 标准国家代码                                           | $\text{Index}$                    |
| $\text{Sport}, \text{Event}$        | $\text{category}$                | 体育大项, 具体事件名称                                       | $\text{Feature}$ (Grouping)       |
| $\text{Medal}$                      | $\text{category}$                | $\text{Gold}, \text{Silver}, \text{Bronze}, \text{No Medal}$ | $\text{Source}$                   |
| $\text{Medal\_Count}$               | $\text{int}$                     | **二元奖牌特征** ($\text{Medal} \rightarrow 1, \text{No Medal} \rightarrow 0$) | $\text{Target (Aggregated)}$      |
| $\text{Name}, \text{Sex}$           | $\text{string}, \text{category}$ | 运动员姓名和性别                                             | $\text{Feature}$ (Identification) |

#### 3. $\text{oly\_program\_events.csv}$ (Model II Structure)

| **Field (字段)**                  | **Data Type (数据类型)** | **Description (描述)**         | **Model Role (模型角色)** |
| --------------------------------- | ------------------------ | ------------------------------ | ------------------------- |
| $\text{Year}$                     | $\text{int}$             | 奥运年份                       | $\text{Index}$            |
| $\text{Sport}, \text{Discipline}$ | $\text{category}$        | 体育大项, 体育学科             | $\text{Feature}$          |
| $\text{Num\_Events}$              | $\text{int}$             | **该项目在当年设立的事件数量** | $\text{Metric}$           |

------

### 三、AI 接口使用规范 (AI Interface Usage Protocol)

#### 1. 数据读取 (Data Ingestion)

所有文件必须使用 $\text{pandas.read\_csv}$ 进行读取，路径为 $\text{CLEANED\_DATA\_PATH} + \text{filename}$。

Python

```
import pandas as pd
CLEANED_DATA_PATH = 'cleaned/'
# 读取 Model I 核心数据
oly_history_full = pd.read_csv(CLEANED_DATA_PATH + 'oly_history_full.csv') 
```

#### 2. 模型输入要求 (Model Input Requirements)

| **Model (模型)**                 | **Base Table (基础表)**                                      | **Target Variable (目标变量)**                 | **Feature Set (特征集)**                                     | **Notes (约束)**                                             |
| -------------------------------- | ------------------------------------------------------------ | ---------------------------------------------- | ------------------------------------------------------------ | ------------------------------------------------------------ |
| **Model I (XGBoost Poisson)**    | $\text{oly\_history\_full}$                                  | $\text{Total\_Medals}$ 或 $\text{Gold}$        | 滞后特征、$\text{Is\_Host}$、$\text{Total\_Events\_Year}$ 等 | 目标变量必须为非负整数。$\text{objective='count:poisson'}$。 |
| **Model II (Project Structure)** | $\text{noc\_discipline\_medals}$, $\text{oly\_program\_events}$ | $\text{Medal\_Count}$ (按 $\text{Sport}$ 聚合) | $\text{Num\_Events}$, $\text{Is\_Host}$                      | 需按 $\text{Sport}$ 和 $\text{Year}$ 进行多级聚合。          |

#### 3. 跨表连接 (Cross-Table Joins)

| **Join Purpose (连接目的)** | **Left Table (左表)**       | **Right Table (右表)**                  | **Join Keys (连接键)**              |
| --------------------------- | --------------------------- | --------------------------------------- | ----------------------------------- |
| 获取项目权重                | $\text{RAW\_MEDALS}$        | $\text{RAW\_PROGRAMS}$ (经长格式转换后) | $\text{Year}$                       |
| 聚合运动员特征              | $\text{oly\_history\_full}$ | $\text{noc\_discipline\_medals}$        | $\text{Year}, \text{Standard\_NOC}$ |