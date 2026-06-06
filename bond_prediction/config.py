"""
债券收益率预测与投资策略 - 全局配置
==============================================
项目配置常量、路径定义、模型超参数、策略参数等
"""

import os
from pathlib import Path

# ============================================================
# 项目路径
# ============================================================
PROJECT_ROOT = Path(__file__).parent.resolve()
DATA_DIR = PROJECT_ROOT / "data"
OUTPUT_DIR = PROJECT_ROOT / "output"
MODEL_DIR = PROJECT_ROOT / "models"
LOG_DIR = PROJECT_ROOT / "logs"

# 自动创建目录
for _d in [DATA_DIR, OUTPUT_DIR, MODEL_DIR, LOG_DIR]:
    _d.mkdir(parents=True, exist_ok=True)

# ============================================================
# 数据源配置
# ============================================================
# RESSet 债券数据 (需要登录)
RESSET_URL = "https://db.resset.com/common/main.jsp"
# 集思录可转债数据
JISILU_URL = "https://www.jisilu.cn/web/data/cb/list"
JISILU_API = "https://www.jisilu.cn/data/cbnew/cb_list_new/"

# 数据文件
RAW_DATA_FILE = DATA_DIR / "bond_raw.csv"
CLEANED_DATA_FILE = DATA_DIR / "bond_cleaned.csv"
FEATURES_DATA_FILE = DATA_DIR / "bond_features.csv"
PREDICTIONS_FILE = OUTPUT_DIR / "predictions.csv"
BACKTEST_RESULT_FILE = OUTPUT_DIR / "backtest_results.csv"

# ============================================================
# 数据采集参数
# ============================================================
# 目标字段
TARGET_COLUMNS = [
    "date",          # 交易日
    "yield",         # 收益率
    "price",         # 债券价格
    "duration",      # 久期
    "volume",        # 成交量
    "coupon_rate",   # 票息利率
]

# 日期范围
DEFAULT_START_DATE = "2015-01-01"
DEFAULT_END_DATE = "2025-12-31"

# HTTP 请求配置
REQUEST_TIMEOUT = 30
REQUEST_RETRY = 3
REQUEST_DELAY = 1.0  # 请求间隔(秒)，避免被封

# ============================================================
# 数据清洗参数
# ============================================================
# 缺失值处理策略: "drop" | "ffill" | "bfill" | "interpolate"
MISSING_STRATEGY = "ffill"
# 收益率异常值范围 (bp)
YIELD_MIN_BP = -100   # -1%
YIELD_MAX_BP = 2000   # 20%

# ============================================================
# 特征工程参数
# ============================================================
# 移动平均窗口
MA_WINDOWS = [5, 10, 20]
# 波动率窗口
VOL_WINDOW = 20
# 收益率变动窗口
RETURN_WINDOWS = [1, 5, 10]

# ============================================================
# LSTM 模型参数
# ============================================================
# 序列长度 (用多少天历史数据预测)
SEQUENCE_LENGTH = 20  # 约1个月交易日，适配462天真实数据
# 预测目标 (未来N天收益率)
PREDICT_HORIZONS = [1, 5, 10]
# 推荐预测周期
DEFAULT_HORIZON = 5

# 模型架构
LSTM_HIDDEN_SIZE = 128
LSTM_NUM_LAYERS = 2
LSTM_DROPOUT = 0.2

# 训练参数
BATCH_SIZE = 32
EPOCHS = 100
LEARNING_RATE = 0.001
WEIGHT_DECAY = 1e-5
EARLY_STOPPING_PATIENCE = 15

# 训练/验证/测试 分割比例
TRAIN_RATIO = 0.80
VAL_RATIO = 0.10
TEST_RATIO = 0.10

# ============================================================
# 策略参数
# ============================================================
# 信号阈值 (收益率变动阈值)
SIGNAL_THRESHOLD = 0.0001  # 0.01% = 1bp
# 初始资金
INITIAL_CASH = 1_000_000.0
# 交易佣金
COMMISSION_RATE = 0.0003  # 万三
# 单次最大持仓比例
MAX_POSITION_RATIO = 0.95
# 是否允许做空
ALLOW_SHORT = False

# ============================================================
# 回测参数
# ============================================================
# 无风险利率 (用于夏普比率)
RISK_FREE_RATE = 0.02  # 2%
# 基准比较
BENCHMARKS = ["buy_and_hold", "shanghai_bond_index"]


def print_config():
    """打印当前配置"""
    print("=" * 55)
    print("  债券收益率预测 & 投资策略 - 配置")
    print("=" * 55)
    print(f"项目根目录:    {PROJECT_ROOT}")
    print(f"数据目录:      {DATA_DIR}")
    print(f"模型目录:      {MODEL_DIR}")
    print(f"序列长度:      {SEQUENCE_LENGTH} 天")
    print(f"预测周期:      {PREDICT_HORIZONS} 天 (默认{DEFAULT_HORIZON}天)")
    print(f"LSTM隐藏层:    {LSTM_HIDDEN_SIZE} x {LSTM_NUM_LAYERS}")
    print(f"训练轮数:      {EPOCHS}")
    print(f"学习率:        {LEARNING_RATE}")
    print(f"信号阈值:      {SIGNAL_THRESHOLD*100:.3f}%")
    print(f"初始资金:      {INITIAL_CASH:,.0f}")
    print(f"佣金费率:      {COMMISSION_RATE*100:.2f}%")
    print("-" * 55)


if __name__ == "__main__":
    print_config()
