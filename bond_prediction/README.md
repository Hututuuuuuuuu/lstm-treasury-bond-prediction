# 债券收益率预测与投资策略

基于 LSTM 深度学习的中国国债收益率预测与量化投资策略系统。

## 项目结构

```
bond_prediction/
├── config.py          # 全局配置 & 超参数
├── data_fetch.py      # 数据采集 (RESSet + 集思录)
├── preprocess.py      # 数据清洗 & 特征工程
├── model_train.py     # LSTM 模型训练 & 评估
├── strategy.py        # 买卖信号生成策略
├── backtest.py        # 回测系统 & 绩效分析
├── main.py            # 主流程编排
├── requirements.txt   # Python 依赖
├── setup_env.bat      # Windows 环境安装脚本
├── README.md          # 本文档
├── data/              # 数据文件目录
├── models/            # 模型保存目录
├── output/            # 输出结果目录
└── logs/              # 日志目录
```

## 环境配置

### 方式一: 自动脚本 (推荐 Windows 用户)

双击运行 `setup_env.bat`，自动创建 conda 环境并安装依赖。

### 方式二: 手动配置

```bash
# 1. 创建 conda 虚拟环境
conda create -n BondHomework python=3.10

# 2. 激活环境
conda activate BondHomework

# 3. 安装 PyTorch
pip install torch --index-url https://download.pytorch.org/whl/cpu

# 4. 安装其余依赖
pip install -r requirements.txt
```

## 快速开始

```bash
# 运行完整流水线 (使用模拟数据)
python main.py

# 分步运行
python main.py --step fetch        # 数据采集
python main.py --step preprocess   # 数据清洗 & 特征工程
python main.py --step train        # LSTM 模型训练
python main.py --step backtest     # 信号生成 & 回测

# 多周期预测 (1日/5日/10日)
python main.py --multi-horizon

# 指定预测周期
python main.py --horizon 5
```

## 模块说明

### 1. 数据采集 (`data_fetch.py`)
- **数据源**: RESSet (国债/利率债) + 集思录 (可转债)
- **支持模式**: 模拟数据(默认) / 本地CSV / 在线请求
- **输出**: `data/raw_treasury.csv`, `data/raw_convertible.csv`

### 2. 特征工程 (`preprocess.py`)
- **清洗**: 异常值检测、缺失值填充、类型转换、时间对齐
- **特征**: MA5/10/20, RSI, MACD, 波动率, 收益率变动
- **输出**: `data/bond_cleaned.csv`, `data/bond_features.csv`

### 3. LSTM 模型 (`model_train.py`)
- **架构**: LSTM(128, 2层) → Dropout → Linear
- **输入**: 60天历史序列 × N个特征
- **输出**: 未来 1/5/10 日收益率变动预测
- **训练**: 早停、学习率调度、梯度裁剪

### 4. 策略 (`strategy.py`)
- **规则**: 预测收益率↓ → 买入, ↑ → 卖出
- **阈值**: 可配置 (默认 1bp)
- **多周期融合**: 加权平均多周期信号

### 5. 回测 (`backtest.py`)
- **引擎**: 简易回测引擎 + Backtrader (可选)
- **指标**: 年化收益率、最大回撤、夏普比率、胜率
- **基准**: Buy & Hold 对比
- **可视化**: 净值曲线、回撤图、收益分布、预测对比图

## 模型评估指标

| 指标 | 说明 |
|------|------|
| MAE | 平均绝对误差 |
| RMSE | 均方根误差 |
| R² | 决定系数 |
| 方向准确率 | 预测方向正确比例 |

## 回测绩效指标

| 指标 | 说明 |
|------|------|
| 年化收益率 | 复合年化回报率 |
| 最大回撤 | 峰值到谷底最大跌幅 |
| 夏普比率 | 风险调整后收益 |
| 卡尔玛比率 | 年化收益/最大回撤 |
| 胜率 | 盈利交易占比 |

## 技术栈

- **Python 3.10**
- **PyTorch** — LSTM 深度学习
- **Pandas / NumPy** — 数据处理
- **Scikit-learn** — 标准化 & 评估
- **Backtrader** — 回测框架
- **Matplotlib** — 可视化

## License

Academic / Research use.
