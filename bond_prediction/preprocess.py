"""
数据清洗 & 特征工程模块
========================
- 清洗: 去除无效日期、处理缺失值、类型转换、时间序列对齐
- 特征: MA5, MA10, MA20, Return, Volatility, MACD, RSI 等
"""

import logging
from typing import Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, MinMaxScaler

from config import (
    MISSING_STRATEGY, YIELD_MIN_BP, YIELD_MAX_BP,
    MA_WINDOWS, VOL_WINDOW, RETURN_WINDOWS,
    SEQUENCE_LENGTH, PREDICT_HORIZONS,
    CLEANED_DATA_FILE, FEATURES_DATA_FILE,
    TRAIN_RATIO, VAL_RATIO, TEST_RATIO,
)

logger = logging.getLogger(__name__)


# ============================================================
# 数据清洗
# ============================================================

def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    对原始债券数据执行清洗流水线。

    步骤:
    1. 统一日期格式、排序、去重
    2. 处理缺失值
    3. 异常值检测与处理
    4. 类型转换与校验
    """
    logger.info("开始数据清洗...")
    n_before = len(df)
    df = df.copy()

    # --- 1. 日期处理 ---
    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"], errors="coerce")
        # 去除无效日期
        df = df.dropna(subset=["date"])
        # 按日期排序
        df = df.sort_values("date").reset_index(drop=True)
        # 去除重复日期 (保留最后一条)
        df = df.drop_duplicates(subset=["date"], keep="last")

    # --- 2. 数值列类型转换 ---
    numeric_cols = ["yield", "price", "duration", "volume", "coupon_rate"]
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # --- 3. 异常值处理 (收益率) ---
    if "yield" in df.columns:
        # 去除极端异常值
        y_min = YIELD_MIN_BP / 10000  # bp -> 小数
        y_max = YIELD_MAX_BP / 10000
        outliers = (df["yield"] < y_min) | (df["yield"] > y_max)
        n_out = outliers.sum()
        if n_out > 0:
            logger.warning(f"检测到 {n_out} 个收益率异常值 (>|{y_max*100:.1f}%|)，已处理")
            df.loc[outliers, "yield"] = np.nan

    # --- 4. 缺失值处理 ---
    if MISSING_STRATEGY == "ffill":
        df = df.ffill()
    elif MISSING_STRATEGY == "bfill":
        df = df.bfill()
    elif MISSING_STRATEGY == "interpolate":
        df = df.interpolate(method="time")
    elif MISSING_STRATEGY == "drop":
        df = df.dropna()

    # 前向填充后仍有NaN的行(开头) → 后向填充
    df = df.bfill()

    # --- 5. 成交量非负检查 ---
    if "volume" in df.columns:
        df.loc[df["volume"] < 0, "volume"] = 0

    # --- 6. 确保列完整性 ---
    for col in numeric_cols:
        if col not in df.columns:
            df[col] = np.nan
    df = df[["date"] + numeric_cols]

    n_after = len(df)
    logger.info(f"数据清洗完成: {n_before} → {n_after} 行 "
                f"(移除 {n_before - n_after} 行)")
    return df


# ============================================================
# 特征工程
# ============================================================

def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    从清洗后数据构建技术指标和特征。

    特征列表:
    - yield: 收益率 (原始)
    - price: 价格
    - duration: 久期
    - volume: 成交量
    - ma_5, ma_10, ma_20: 移动平均
    - return_1d, return_5d, return_10d: 收益率变动
    - volatility_20d: 20日波动率
    - volume_ma_5: 成交量移动平均
    - yield_ma_diff_5, _10, _20: 收益率与MA的偏离
    - rsi_14: RSI 指标
    """
    logger.info("开始特征工程...")
    df = df.copy().sort_values("date").reset_index(drop=True)

    # --- 移动平均 ---
    for w in MA_WINDOWS:
        df[f"ma_{w}"] = df["yield"].rolling(window=w, min_periods=1).mean()

    # --- 收益率变动 (绝对变动) ---
    for w in RETURN_WINDOWS:
        df[f"return_{w}d"] = df["yield"].diff(w)

    # --- 收益率变动 (相对变动, %) ---
    for w in RETURN_WINDOWS:
        df[f"return_pct_{w}d"] = df["yield"].pct_change(w) * 100

    # --- 波动率 ---
    df[f"volatility_{VOL_WINDOW}d"] = (
        df["yield"]
        .rolling(window=VOL_WINDOW, min_periods=5)
        .std()
    )

    # --- 成交量移动平均 ---
    df["volume_ma_5"] = df["volume"].rolling(window=5, min_periods=1).mean()

    # --- 收益率与MA的偏离 ---
    for w in MA_WINDOWS:
        df[f"yield_ma_diff_{w}"] = df["yield"] - df[f"ma_{w}"]

    # --- RSI (14日) ---
    df["rsi_14"] = _compute_rsi(df["yield"], window=14)

    # --- MACD ---
    df["macd"], df["macd_signal"], df["macd_hist"] = _compute_macd(df["yield"])

    # --- 价格变动 ---
    df["price_return_1d"] = df["price"].pct_change(1)

    # --- 久期调整收益率 ---
    if "duration" in df.columns:
        df["duration_adj_yield"] = df["yield"] / df["duration"]

    # --- 去除特征中的 NaN ---
    df = df.bfill().ffill()

    logger.info(f"特征工程完成: {len(df.columns)} 列, {len(df)} 行")
    logger.info(f"特征列表: {list(df.columns)}")

    return df


def _compute_rsi(series: pd.Series, window: int = 14) -> pd.Series:
    """计算 RSI 指标"""
    delta = series.diff()
    gain = delta.clip(lower=0)
    loss = (-delta).clip(lower=0)
    avg_gain = gain.rolling(window=window, min_periods=window).mean()
    avg_loss = loss.rolling(window=window, min_periods=window).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    rsi = 100 - (100 / (1 + rs))
    return rsi


def _compute_macd(
    series: pd.Series,
    fast: int = 12,
    slow: int = 26,
    signal: int = 9,
) -> Tuple[pd.Series, pd.Series, pd.Series]:
    """计算 MACD 指标"""
    ema_fast = series.ewm(span=fast, adjust=False).mean()
    ema_slow = series.ewm(span=slow, adjust=False).mean()
    macd_line = ema_fast - ema_slow
    signal_line = macd_line.ewm(span=signal, adjust=False).mean()
    histogram = macd_line - signal_line
    return macd_line, signal_line, histogram


# ============================================================
# 数据预处理流水线
# ============================================================

def run_preprocessing_pipeline(
    df: pd.DataFrame,
    save_intermediate: bool = True,
) -> pd.DataFrame:
    """
    完整预处理流水线: 清洗 → 特征工程 → 标准化

    Returns
    -------
    pd.DataFrame 包含清洗后数据和所有特征的完整数据集
    """
    # 1. 清洗
    cleaned = clean_data(df)
    if save_intermediate:
        cleaned.to_csv(CLEANED_DATA_FILE, index=False, encoding="utf-8-sig")
        logger.info(f"清洗数据已保存: {CLEANED_DATA_FILE}")

    # 2. 特征工程
    featured = engineer_features(cleaned)
    if save_intermediate:
        featured.to_csv(FEATURES_DATA_FILE, index=False, encoding="utf-8-sig")
        logger.info(f"特征数据已保存: {FEATURES_DATA_FILE}")

    return featured


# ============================================================
# 数据分割 & 标准化
# ============================================================

def prepare_model_data(
    df: pd.DataFrame,
    target_col: str = "yield",
    sequence_length: int = SEQUENCE_LENGTH,
    horizon: int = 5,
) -> dict:
    """
    准备 LSTM 模型训练/验证/测试数据。

    1. 按时间顺序分割 (不打乱)
    2. 标准化特征
    3. 构建序列样本 (X: [seq_len, features], y: target)

    Returns
    -------
    dict with keys:
        X_train, y_train, X_val, y_val, X_test, y_test
        scaler_X, scaler_y, feature_names, dates
    """
    logger.info(f"准备模型数据: sequence_length={sequence_length}, horizon={horizon}")

    # 排除非特征列
    exclude_cols = ["date"]
    feature_cols = [c for c in df.columns if c not in exclude_cols]
    logger.info(f"特征数量: {len(feature_cols)}")

    # 创建预测目标: 未来 horizon 天收益率变动
    df = df.copy()
    df["target"] = df[target_col].shift(-horizon) - df[target_col]

    # 移除最后 horizon 行 (没有目标值)
    df = df.dropna(subset=["target"])

    # 按时间分割
    n = len(df)
    train_end = int(n * TRAIN_RATIO)
    val_end = int(n * (TRAIN_RATIO + VAL_RATIO))

    train_df = df.iloc[:train_end]
    val_df = df.iloc[train_end:val_end]
    test_df = df.iloc[val_end:]

    logger.info(f"数据分割: 训练 {len(train_df)}, 验证 {len(val_df)}, 测试 {len(test_df)}")

    # 标准化
    scaler_X = StandardScaler()
    scaler_y = StandardScaler()

    X_train_raw = train_df[feature_cols].values.astype(np.float64)
    y_train_raw = train_df["target"].values.reshape(-1, 1).astype(np.float64)

    X_train_norm = scaler_X.fit_transform(X_train_raw)
    y_train_norm = scaler_y.fit_transform(y_train_raw)

    X_val_norm = scaler_X.transform(val_df[feature_cols].values.astype(np.float64))
    y_val_norm = scaler_y.transform(val_df["target"].values.reshape(-1, 1).astype(np.float64))

    X_test_norm = scaler_X.transform(test_df[feature_cols].values.astype(np.float64))
    y_test_norm = scaler_y.transform(test_df["target"].values.reshape(-1, 1).astype(np.float64))

    # 构建序列
    X_train_seq, y_train_seq = _build_sequences(X_train_norm, y_train_norm, sequence_length)
    X_val_seq, y_val_seq = _build_sequences(X_val_norm, y_val_norm, sequence_length)
    X_test_seq, y_test_seq = _build_sequences(X_test_norm, y_test_norm, sequence_length)

    logger.info(f"序列构建完成 - X_train: {X_train_seq.shape}, y_train: {y_train_seq.shape}")

    return {
        "X_train": X_train_seq,
        "y_train": y_train_seq,
        "X_val": X_val_seq,
        "y_val": y_val_seq,
        "X_test": X_test_seq,
        "y_test": y_test_seq,
        "scaler_X": scaler_X,
        "scaler_y": scaler_y,
        "feature_names": feature_cols,
        "train_dates": train_df["date"].values[sequence_length:],
        "val_dates": val_df["date"].values[sequence_length:],
        "test_dates": test_df["date"].values[sequence_length:],
    }


def _build_sequences(
    X: np.ndarray,
    y: np.ndarray,
    seq_len: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    将时间序列数据构建为 (samples, seq_len, features) 格式。
    """
    samples = len(X) - seq_len
    if samples <= 0:
        raise ValueError(f"数据不足: 需要 >{seq_len} 条, 实际 {len(X)} 条")

    X_seq = np.zeros((samples, seq_len, X.shape[1]), dtype=np.float64)
    y_seq = np.zeros((samples, 1), dtype=np.float64)

    for i in range(samples):
        X_seq[i] = X[i:i + seq_len]
        y_seq[i] = y[i + seq_len]

    return X_seq, y_seq


# ============================================================
# 命令行入口
# ============================================================

if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    print("\n" + "=" * 55)
    print("  数据清洗 & 特征工程模块")
    print("=" * 55)

    # 使用数据采集模块生成的数据
    from data_fetch import fetch_all_data
    data = fetch_all_data(use_mock=True, save_raw=False)
    raw_df = data["treasury"]

    # 运行预处理流水线
    featured_df = run_preprocessing_pipeline(raw_df, save_intermediate=True)

    print(f"\n[清洗后数据统计]")
    print(featured_df.describe())

    # 准备模型数据
    model_data = prepare_model_data(featured_df, horizon=5)
    print(f"\n[模型数据形状]")
    for k, v in model_data.items():
        if hasattr(v, "shape"):
            print(f"  {k}: {v.shape}")
