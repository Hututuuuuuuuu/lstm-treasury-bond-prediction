"""
买卖信号生成策略模块
====================
基于 LSTM 预测的收益率变动生成买卖信号。

核心规则:
  - 预测收益率下降 (Δy < -threshold) → 买入 (预期价格上涨)
  - 预测收益率上升 (Δy > +threshold) → 卖出 (预期价格下跌)
  - 预测变动在阈值内 → 持有/观望

扩展:
  - 多周期信号融合 (1日+5日+10日)
  - 置信度加权
"""

import logging
from typing import Optional

import numpy as np
import pandas as pd

from config import SIGNAL_THRESHOLD, DEFAULT_HORIZON

logger = logging.getLogger(__name__)


# ============================================================
# 信号生成器
# ============================================================

class BondTradingSignalGenerator:
    """
    基于收益率预测的买卖信号生成器。

    Parameters
    ----------
    threshold : float
        信号触发阈值 (收益率变动的绝对值)
    use_confidence : bool
        是否使用预测置信度进行加权
    """

    # 信号枚举
    BUY = 1        # 买入
    SELL = -1      # 卖出
    HOLD = 0       # 持有

    SIGNAL_LABELS = {
        BUY: "BUY",
        SELL: "SELL",
        HOLD: "HOLD",
    }

    def __init__(
        self,
        threshold: float = SIGNAL_THRESHOLD,
        use_confidence: bool = False,
    ):
        self.threshold = threshold
        self.use_confidence = use_confidence

    def generate_signals(
        self,
        predictions: np.ndarray,
        actuals: Optional[np.ndarray] = None,
        dates: Optional[np.ndarray] = None,
    ) -> pd.DataFrame:
        """
        根据预测值生成买卖信号。

        Parameters
        ----------
        predictions : np.ndarray shape (n,)
            模型预测的收益率变动
        actuals : np.ndarray shape (n,), optional
            真实的收益率变动 (用于评估信号质量)
        dates : np.ndarray, optional
            交易日

        Returns
        -------
        pd.DataFrame with columns: date, prediction, actual, signal, signal_label
        """
        pred = predictions.flatten()

        # 生成信号
        signals = np.zeros(len(pred), dtype=int)
        signals[pred < -self.threshold] = self.BUY     # 收益率下降 → 买入
        signals[pred > self.threshold] = self.SELL      # 收益率上升 → 卖出
        # 剩余保持 HOLD

        # 构建结果 DataFrame
        result = pd.DataFrame({
            "prediction": pred,
            "signal": signals,
            "signal_label": [self.SIGNAL_LABELS[s] for s in signals],
        })

        if dates is not None:
            result.insert(0, "date", dates)
        if actuals is not None:
            result["actual"] = actuals.flatten()

        # 信号统计
        n_buy = (signals == self.BUY).sum()
        n_sell = (signals == self.SELL).sum()
        n_hold = (signals == self.HOLD).sum()
        logger.info(
            f"信号生成: BUY={n_buy}, SELL={n_sell}, HOLD={n_hold} "
            f"(总计 {len(pred)}, 阈值={self.threshold*100:.3f}%)"
        )

        return result

    def generate_signals_with_confidence(
        self,
        predictions: dict[int, np.ndarray],  # {horizon: predictions}
        weights: Optional[dict[int, float]] = None,
        dates: Optional[np.ndarray] = None,
    ) -> pd.DataFrame:
        """
        融合多周期预测信号，使用置信度加权。

        Parameters
        ----------
        predictions : dict
            各周期的预测值 {1: array, 5: array, 10: array}
        weights : dict, optional
            各周期的权重 (默认等权)
        dates : np.ndarray, optional

        Returns
        -------
        pd.DataFrame 加权融合后的信号
        """
        if weights is None:
            weights = {h: 1.0 / len(predictions) for h in predictions}

        # 确保长度一致
        lens = [len(v) for v in predictions.values()]
        min_len = min(lens)
        logger.info(f"多周期融合: horizons={list(predictions.keys())}, "
                    f"样本数统一为 {min_len}")

        # 加权平均预测
        weighted_pred = np.zeros(min_len)
        for h, pred in predictions.items():
            weighted_pred += weights.get(h, 0) * pred.flatten()[:min_len]

        return self.generate_signals(
            weighted_pred,
            dates=dates[:min_len] if dates is not None else None,
        )


# ============================================================
# 信号评估
# ============================================================

def evaluate_signals(
    signals_df: pd.DataFrame,
    price_changes: Optional[np.ndarray] = None,
) -> dict:
    """
    评估买卖信号的质量。

    Returns
    -------
    dict 包含:
        - signal_counts: 各类信号计数
        - signal_ratios: 各类信号比例
        - correct_rate: 方向正确率 (如果有实际值)
        - avg_return_per_signal: 每个信号类型的平均收益
    """
    result = {}

    # 信号分布
    counts = signals_df["signal"].value_counts().to_dict()
    total = len(signals_df)
    result["signal_counts"] = {
        BondTradingSignalGenerator.SIGNAL_LABELS.get(k, str(k)): v
        for k, v in counts.items()
    }
    result["signal_ratios"] = {
        k: v / total for k, v in result["signal_counts"].items()
    }

    # 方向正确率
    if "actual" in signals_df.columns:
        pred_dir = np.sign(signals_df["prediction"])
        actual_dir = np.sign(signals_df["actual"])
        # 排除零值
        mask = (pred_dir != 0) & (actual_dir != 0)
        if mask.sum() > 0:
            result["direction_accuracy"] = float(
                np.mean(pred_dir[mask] == actual_dir[mask])
            )
        else:
            result["direction_accuracy"] = 0.0

    # 每个信号的收益
    if price_changes is not None and "signal" in signals_df.columns:
        for sig_val, sig_name in BondTradingSignalGenerator.SIGNAL_LABELS.items():
            sig_mask = signals_df["signal"].values == sig_val
            if sig_mask.sum() > 0:
                result[f"avg_return_{sig_name.lower()}"] = float(
                    np.mean(price_changes[sig_mask])
                )

    return result


def generate_signal_report(signals_df: pd.DataFrame) -> str:
    """生成信号报告文本"""
    stats = evaluate_signals(signals_df)

    lines = [
        "=" * 55,
        "  买卖信号报告",
        "=" * 55,
        f"总信号数: {len(signals_df)}",
        "",
        "信号分布:",
    ]
    for k, v in stats.get("signal_counts", {}).items():
        ratio = stats.get("signal_ratios", {}).get(k, 0)
        lines.append(f"  {k:>6s}: {v:6d} ({ratio:6.1%})")

    if "direction_accuracy" in stats:
        lines.append(f"\n方向预测准确率: {stats['direction_accuracy']:.2%}")

    return "\n".join(lines)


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
    print("  买卖信号生成模块")
    print("=" * 55)

    # 演示: 用随机预测生成信号
    rng = np.random.default_rng(42)
    dummy_pred = rng.normal(0, 0.0005, 200)
    dummy_actual = rng.normal(0, 0.0005, 200)

    generator = BondTradingSignalGenerator(threshold=0.0001)
    signals_df = generator.generate_signals(dummy_pred, dummy_actual)
    print(generate_signal_report(signals_df))
    print(signals_df.head(15))

    # 多周期融合演示
    print("\n[多周期信号融合]")
    preds = {
        1: rng.normal(0, 0.0005, 200),
        5: rng.normal(0, 0.0003, 200),
        10: rng.normal(0, 0.0002, 200),
    }
    fused = generator.generate_signals_with_confidence(preds)
    print(generate_signal_report(fused))
