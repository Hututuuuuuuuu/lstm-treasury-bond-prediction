"""
回测系统模块
============
基于 Backtrader 构建债券投资策略回测框架。

功能:
  - 基于预测信号执行交易
  - 计算年化收益率、最大回撤、夏普比率、累计收益率
  - 与 Buy & Hold 基准对比
  - 生成回测报告和可视化

指标说明:
  - 年化收益率 (Annualized Return): 复合年化回报
  - 最大回撤 (Max Drawdown): 最大峰值到谷底跌幅
  - 夏普比率 (Sharpe Ratio): 风险调整后收益
  - 累计收益率 (Cumulative Return): 整个回测期总回报
"""

import logging
from datetime import datetime
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # 无 GUI 后端
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

from config import (
    INITIAL_CASH, COMMISSION_RATE,
    RISK_FREE_RATE, OUTPUT_DIR,
)

logger = logging.getLogger(__name__)

# 设置中文字体 (自动检测可用字体)
import matplotlib.font_manager as fm
_available_fonts = {f.name for f in fm.fontManager.ttflist}
_cjk_fonts = ["SimHei", "Microsoft YaHei", "WenQuanYi Micro Hei", "Noto Sans CJK SC"]
_found_cjk = [f for f in _cjk_fonts if f in _available_fonts]
if _found_cjk:
    plt.rcParams["font.sans-serif"] = _found_cjk + ["DejaVu Sans"]
    _USE_CJK = True
else:
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans"]
    _USE_CJK = False
plt.rcParams["axes.unicode_minus"] = False


# ============================================================
# Backtrader 策略封装
# ============================================================

# 尝试导入 Backtrader
try:
    import backtrader as bt
    HAS_BACKTRADER = True
    logger.info("Backtrader 已加载")
except ImportError:
    HAS_BACKTRADER = False
    logger.warning("Backtrader 未安装，将使用简易回测引擎")


# ============================================================
# 简易回测引擎 (不依赖 Backtrader)
# ============================================================

class SimpleBacktestEngine:
    """
    简易回测引擎 — 不依赖 Backtrader。
    支持基于信号的组合管理和绩效计算。
    """

    def __init__(
        self,
        initial_cash: float = INITIAL_CASH,
        commission_rate: float = COMMISSION_RATE,
    ):
        self.initial_cash = initial_cash
        self.commission_rate = commission_rate

        # 回测状态
        self.cash = initial_cash
        self.position = 0.0     # 持仓市值
        self.position_shares = 0.0
        self.total_value_history: list[float] = []
        self.trade_log: list[dict] = []
        self.dates: list = []

    def run(
        self,
        prices: np.ndarray,
        signals: np.ndarray,
        dates: Optional[np.ndarray] = None,
        price_available: bool = True,
    ) -> dict:
        """
        执行回测。

        Parameters
        ----------
        prices : np.ndarray
            每日价格序列
        signals : np.ndarray
            每日信号: 1=买入, -1=卖出, 0=持有
        dates : np.ndarray, optional
            交易日
        price_available : bool
            债券是否可交易 (某些日期可能无法买卖)

        Returns
        -------
        dict 回测结果
        """
        n = len(prices)
        self.cash = self.initial_cash
        self.position = 0.0
        self.total_value_history = []
        self.trade_log = []
        self.dates = []

        for i in range(n):
            price = prices[i]
            signal_i = signals[i] if i < len(signals) else 0

            # 执行交易
            if price_available and signal_i != 0:
                self._execute_trade(signal_i, price, i, dates[i] if dates is not None else i)

            # 持仓市值更新
            if self.position_shares > 0:
                self.position = self.position_shares * price

            # 记录总资产
            total_value = self.cash + self.position
            self.total_value_history.append(total_value)
            self.dates.append(dates[i] if dates is not None else i)

        # 计算绩效
        result = self._compute_performance()

        logger.info(
            f"回测完成: 总收益 {result['total_return']:.2%}, "
            f"年化收益 {result['annual_return']:.2%}, "
            f"夏普比率 {result['sharpe_ratio']:.2f}"
        )
        return result

    def _execute_trade(self, signal: int, price: float, idx: int, date) -> None:
        """
        执行单笔交易。
        signal: 1=买入(满仓), -1=卖出(清仓)
        """
        if signal == 1 and self.cash > 0:
            # 全仓买入
            commission = self.cash * self.commission_rate
            invest_amount = self.cash - commission
            self.position_shares = invest_amount / price
            self.cash = 0.0
            self.trade_log.append({
                "date": date,
                "action": "BUY",
                "price": price,
                "shares": self.position_shares,
                "commission": commission,
                "total_value": self.cash + self.position_shares * price,
            })
            logger.debug(f"[{date}] BUY  {self.position_shares:.0f}股 @ {price:.4f}")

        elif signal == -1 and self.position_shares > 0:
            # 全仓卖出
            proceeds = self.position_shares * price
            commission = proceeds * self.commission_rate
            self.cash = proceeds - commission
            self.position_shares = 0.0
            self.position = 0.0
            self.trade_log.append({
                "date": date,
                "action": "SELL",
                "price": price,
                "proceeds": proceeds,
                "commission": commission,
                "total_value": self.cash,
            })
            logger.debug(f"[{date}] SELL {proceeds:.2f}元 @ {price:.4f}")

    def _compute_performance(self) -> dict:
        """计算回测绩效指标"""
        values = np.array(self.total_value_history)
        n = len(values)

        if n < 2:
            return {"total_return": 0.0, "annual_return": 0.0,
                    "max_drawdown": 0.0, "sharpe_ratio": 0.0}

        # 日收益率
        daily_returns = np.diff(values) / (values[:-1] + 1e-12)

        # 总收益率
        total_return = (values[-1] / self.initial_cash) - 1

        # 年化收益率 (假设252个交易日)
        trading_days = 252
        years = n / trading_days
        if years > 0:
            annual_return = (1 + total_return) ** (1 / years) - 1
        else:
            annual_return = 0.0

        # 最大回撤
        peak = np.maximum.accumulate(values)
        drawdowns = (values - peak) / (peak + 1e-12)
        max_drawdown = float(np.min(drawdowns))

        # 最大回撤持续期
        max_dd_end = int(np.argmin(drawdowns))
        max_dd_start = int(np.argmax(values[:max_dd_end + 1]))
        max_dd_duration = max_dd_end - max_dd_start

        # 夏普比率
        excess_returns = daily_returns - (RISK_FREE_RATE / trading_days)
        if daily_returns.std() > 1e-12:
            sharpe_ratio = float(np.sqrt(trading_days) * excess_returns.mean() / daily_returns.std())
        else:
            sharpe_ratio = 0.0

        # 卡尔玛比率 (年化收益 / 最大回撤)
        calmar_ratio = annual_return / abs(max_drawdown) if max_drawdown != 0 else 0.0

        # 胜率
        if self.trade_log:
            trades = self.trade_log
            round_trips = []
            for i in range(0, len(trades) - 1, 2):
                if trades[i]["action"] == "BUY" and trades[i + 1]["action"] == "SELL":
                    buy_val = trades[i]["total_value"]
                    sell_val = trades[i + 1]["total_value"]
                    round_trips.append((sell_val - buy_val) / buy_val)
            win_rate = np.mean([1 for r in round_trips if r > 0]) if round_trips else 0.0
            avg_win = np.mean([r for r in round_trips if r > 0]) if any(r > 0 for r in round_trips) else 0.0
            avg_loss = np.mean([r for r in round_trips if r < 0]) if any(r < 0 for r in round_trips) else 0.0
        else:
            win_rate = avg_win = avg_loss = 0.0

        return {
            "total_return": float(total_return),
            "annual_return": float(annual_return),
            "max_drawdown": max_drawdown,
            "max_dd_duration": max_dd_duration,
            "sharpe_ratio": float(sharpe_ratio),
            "calmar_ratio": float(calmar_ratio),
            "win_rate": float(win_rate),
            "avg_win": float(avg_win),
            "avg_loss": float(avg_loss),
            "n_trades": len(self.trade_log),
            "total_value_history": values.tolist(),
            "daily_returns": daily_returns.tolist(),
            "initial_cash": self.initial_cash,
            "final_value": float(values[-1]),
        }


# ============================================================
# 基准策略
# ============================================================

class BenchmarkStrategies:
    """基准比较策略"""

    @staticmethod
    def buy_and_hold(prices: np.ndarray, initial_cash: float = INITIAL_CASH) -> dict:
        """
        Buy & Hold 策略: 期初全仓买入，期末卖出。
        """
        n = len(prices)
        shares = initial_cash / prices[0]
        values = shares * prices

        total_return = (values[-1] / initial_cash) - 1
        daily_returns = np.diff(values) / (values[:-1] + 1e-12)
        trading_days = 252
        years = n / trading_days

        annual_return = (1 + total_return) ** (1 / years) - 1 if years > 0 else 0

        peak = np.maximum.accumulate(values)
        drawdowns = (values - peak) / (peak + 1e-12)
        max_drawdown = float(np.min(drawdowns))

        excess = daily_returns - (RISK_FREE_RATE / trading_days)
        sharpe = float(np.sqrt(trading_days) * excess.mean() / daily_returns.std()) \
            if daily_returns.std() > 0 else 0.0

        return {
            "name": "Buy & Hold",
            "total_return": float(total_return),
            "annual_return": float(annual_return),
            "max_drawdown": max_drawdown,
            "sharpe_ratio": float(sharpe),
            "final_value": float(values[-1]),
            "values": values.tolist(),
        }


# ============================================================
# Backtrader 策略 (如已安装)
# ============================================================

if HAS_BACKTRADER:

    class BondPredictionStrategy(bt.Strategy):
        """
        Backtrader 策略: 基于预测信号的债券交易。
        """

        params = dict(
            signal_threshold=0.0001,
        )

        def __init__(self):
            self.signal_line = self.datas[0].signal
            self.order = None

        def next(self):
            if self.order:
                return  # 有未完成订单

            signal = self.signal_line[0]

            if signal == 1 and not self.position:
                # 买入
                size = int(self.broker.getcash() / self.data.close[0])
                self.order = self.buy(size=size)
            elif signal == -1 and self.position:
                # 卖出
                self.order = self.sell(size=self.position.size)

        def notify_order(self, order):
            if order.status in [order.Completed, order.Canceled, order.Margin]:
                self.order = None

    def run_backtrader_backtest(
        prices: np.ndarray,
        signals: np.ndarray,
        initial_cash: float = INITIAL_CASH,
        commission_rate: float = COMMISSION_RATE,
    ) -> dict:
        """
        使用 Backtrader 执行回测。

        Returns
        -------
        dict 回测结果
        """
        cerebro = bt.Cerebro()

        # 数据
        data = bt.feeds.PandasData(
            dataname=pd.DataFrame({
                "close": prices,
                "signal": signals,
            }),
        )
        cerebro.adddata(data)

        # 策略
        cerebro.addstrategy(BondPredictionStrategy)

        # 资金 & 佣金
        cerebro.broker.setcash(initial_cash)
        cerebro.broker.setcommission(commission=commission_rate)

        # 分析器
        cerebro.addanalyzer(bt.analyzers.SharpeRatio, _name="sharpe", riskfreerate=RISK_FREE_RATE)
        cerebro.addanalyzer(bt.analyzers.DrawDown, _name="drawdown")
        cerebro.addanalyzer(bt.analyzers.Returns, _name="returns")
        cerebro.addanalyzer(bt.analyzers.TradeAnalyzer, _name="trades")

        # 运行
        start_value = cerebro.broker.getvalue()
        results = cerebro.run()
        final_value = cerebro.broker.getvalue()
        strat = results[0]

        # 提取指标
        sharpe = strat.analyzers.sharpe.get_analysis()
        drawdown = strat.analyzers.drawdown.get_analysis()
        returns = strat.analyzers.returns.get_analysis()
        trades = strat.analyzers.trades.get_analysis()

        return {
            "framework": "backtrader",
            "initial_cash": start_value,
            "final_value": final_value,
            "total_return": (final_value / start_value) - 1,
            "sharpe_ratio": sharpe.get("sharperatio", 0) or 0,
            "max_drawdown": drawdown.get("max", {}).get("drawdown", 0) / 100,
            "trade_count": trades.get("total", {}).get("total", 0),
        }


# ============================================================
# 回测运行 & 比较
# ============================================================

def run_backtest(
    prices: np.ndarray,
    signals: np.ndarray,
    dates: Optional[np.ndarray] = None,
    use_backtrader: bool = False,
) -> dict:
    """
    执行回测并返回结果。

    Parameters
    ----------
    prices : np.ndarray
        债券价格序列
    signals : np.ndarray
        交易信号序列
    dates : np.ndarray, optional
        交易日
    use_backtrader : bool
        是否使用 Backtrader

    Returns
    -------
    dict 回测结果 + 基准比较
    """
    logger.info("=" * 55)
    logger.info("  回测系统")
    logger.info("=" * 55)

    # 主策略回测
    if use_backtrader and HAS_BACKTRADER:
        logger.info("使用 Backtrader 回测引擎")
        result = run_backtrader_backtest(prices, signals)
    else:
        logger.info("使用简易回测引擎")
        engine = SimpleBacktestEngine()
        result = engine.run(prices, signals, dates)

    # 基准: Buy & Hold
    bh_result = BenchmarkStrategies.buy_and_hold(prices)
    result["benchmark"] = bh_result

    # 超额收益
    result["excess_return"] = result.get("total_return", 0) - bh_result["total_return"]
    result["excess_annual"] = result.get("annual_return", 0) - bh_result["annual_return"]

    # 打印对比
    _print_comparison(result)

    # 保存结果
    _save_results(result, dates)

    return result


def _print_comparison(result: dict) -> None:
    """打印策略 vs 基准对比"""
    if _USE_CJK:
        title = "回测绩效对比"
        header = f"{'指标':<22} {'策略':>16} {'Buy & Hold':>16}"
        metric_names = ["总收益率", "年化收益率", "最大回撤", "夏普比率", "胜率"]
        excess_label = "超额收益"
    else:
        title = "Backtest Performance Comparison"
        header = f"{'Metric':<22} {'Strategy':>16} {'Buy & Hold':>16}"
        metric_names = ["Total Return", "Annual Return", "Max Drawdown", "Sharpe Ratio", "Win Rate"]
        excess_label = "Excess Return"

    print("\n" + "=" * 70)
    print(f"  {title}")
    print("=" * 70)
    print(header)
    print("-" * 70)

    bh = result.get("benchmark", {})

    metric_keys = ["total_return", "annual_return", "max_drawdown", "sharpe_ratio", "win_rate"]
    formats = ["{:.2%}", "{:.2%}", "{:.2%}", "{:.2f}", "{:.2%}"]

    for name, key, fmt in zip(metric_names, metric_keys, formats):
        strategy_val = result.get(key, 0)
        bench_val = bh.get(key, 0)
        if isinstance(strategy_val, (int, float)):
            print(f"{name:<22} {fmt.format(strategy_val):>16} {fmt.format(bench_val):>16}")

    print("-" * 70)
    print(f"{excess_label:<22} {result.get('excess_return', 0):>15.2%}")
    print("=" * 70)


def _save_results(result: dict, dates: Optional[np.ndarray] = None) -> None:
    """保存回测结果数据"""
    # 净值曲线
    values = result.get("total_value_history", [])
    bh_values = result.get("benchmark", {}).get("values", [])

    if dates is not None:
        index = dates
    else:
        index = range(max(len(values), len(bh_values)))

    df = pd.DataFrame({
        "date": list(index),
        "strategy_value": list(values) + [np.nan] * (len(index) - len(values)),
        "benchmark_value": list(bh_values) + [np.nan] * (len(index) - len(bh_values)),
    })

    fpath = OUTPUT_DIR / "backtest_equity.csv"
    df.to_csv(fpath, index=False, encoding="utf-8-sig")
    logger.info(f"回测净值已保存: {fpath}")


# ============================================================
# 可视化
# ============================================================

def plot_backtest_results(
    result: dict,
    dates: Optional[np.ndarray] = None,
    save_path: Optional[Path] = None,
) -> str:
    """
    生成回测可视化图。

    生成4张子图:
    1. 净值曲线 (策略 vs Buy & Hold)
    2. 回撤曲线
    3. 日收益分布
    4. 年度收益柱状图
    """
    # 标签 (中英文 fallback)
    if _USE_CJK:
        title_main = "债券投资策略回测报告"
        lbl_strategy, lbl_cum_nav, lbl_nav = "策略", "累计净值曲线", "净值"
        lbl_drawdown_title, lbl_drawdown_ylabel = "回撤曲线", "回撤"
        lbl_dist_title, lbl_dist_x, lbl_dist_y, lbl_mean = "日收益率分布", "日收益率 (%)", "频次", "均值"
        summary_title = "回测绩效汇总"
        summary_lines = [
            f"总收益率:     {result.get('total_return', 0):.2%}",
            f"年化收益率:   {result.get('annual_return', 0):.2%}",
            f"最大回撤:     {result.get('max_drawdown', 0):.2%}",
            f"夏普比率:     {result.get('sharpe_ratio', 0):.2f}",
            f"卡尔玛比率:   {result.get('calmar_ratio', 0):.2f}",
            f"胜率:         {result.get('win_rate', 0):.2%}",
            f"交易次数:     {result.get('n_trades', 0)}",
            f"",
            f"初始资金:     {result.get('initial_cash', 0):,.0f}",
            f"最终资金:     {result.get('final_value', 0):,.0f}",
        ]
    else:
        title_main = "Bond Strategy Backtest Report"
        lbl_strategy, lbl_cum_nav, lbl_nav = "Strategy", "Cumulative NAV", "NAV"
        lbl_drawdown_title, lbl_drawdown_ylabel = "Drawdown", "Drawdown"
        lbl_dist_title, lbl_dist_x, lbl_dist_y, lbl_mean = "Daily Returns Distribution", "Daily Return (%)", "Frequency", "Mean"
        summary_title = "Performance Summary"
        summary_lines = [
            f"Total Return:     {result.get('total_return', 0):.2%}",
            f"Annual Return:    {result.get('annual_return', 0):.2%}",
            f"Max Drawdown:     {result.get('max_drawdown', 0):.2%}",
            f"Sharpe Ratio:     {result.get('sharpe_ratio', 0):.2f}",
            f"Calmar Ratio:     {result.get('calmar_ratio', 0):.2f}",
            f"Win Rate:         {result.get('win_rate', 0):.2%}",
            f"Trades:           {result.get('n_trades', 0)}",
            f"",
            f"Initial Cash:     {result.get('initial_cash', 0):,.0f}",
            f"Final Value:      {result.get('final_value', 0):,.0f}",
        ]

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle(title_main, fontsize=16, fontweight="bold")

    values = np.array(result.get("total_value_history", []))
    bh_values = np.array(result.get("benchmark", {}).get("values", []))

    if dates is not None and len(dates) > 1:
        x_axis = dates if len(dates) == len(values) else range(len(values))
    else:
        x_axis = range(len(values))

    # 图1: 净值曲线
    ax1 = axes[0, 0]
    ax1.plot(x_axis, values / values[0], label=lbl_strategy, linewidth=1.5, color="#1f77b4")
    if len(bh_values) == len(values):
        ax1.plot(x_axis, bh_values / bh_values[0], label="Buy & Hold",
                 linewidth=1.5, linestyle="--", color="#ff7f0e")
    ax1.axhline(y=1.0, color="gray", linestyle=":", alpha=0.5)
    ax1.set_title(lbl_cum_nav)
    ax1.set_ylabel(lbl_nav)
    ax1.legend(loc="upper left")
    ax1.grid(True, alpha=0.3)

    # x轴日期格式化
    if dates is not None and len(dates) > 1:
        ax1.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
        ax1.xaxis.set_major_locator(mdates.YearLocator())

    # 图2: 回撤曲线
    ax2 = axes[0, 1]
    peak_vals = np.maximum.accumulate(values)
    drawdowns = (values - peak_vals) / (peak_vals + 1e-12)
    ax2.fill_between(x_axis, 0, drawdowns, color="#d62728", alpha=0.3)
    ax2.plot(x_axis, drawdowns, color="#d62728", linewidth=0.8)
    ax2.set_title(lbl_drawdown_title)
    ax2.set_ylabel(lbl_drawdown_ylabel)
    ax2.set_ylim(min(np.min(drawdowns) * 1.1, -0.01), 0.01)
    ax2.grid(True, alpha=0.3)

    # 图3: 日收益分布
    ax3 = axes[1, 0]
    daily_returns = np.array(result.get("daily_returns", []))
    if len(daily_returns) > 0:
        ax3.hist(daily_returns * 100, bins=50, color="#2ca02c", alpha=0.7, edgecolor="white")
        ax3.axvline(x=0, color="red", linestyle="--", alpha=0.5)
        ax3.axvline(x=daily_returns.mean() * 100, color="blue", linestyle="-",
                    label=f"{lbl_mean}: {daily_returns.mean()*100:.4f}%")
        ax3.set_title(lbl_dist_title)
        ax3.set_xlabel(lbl_dist_x)
        ax3.set_ylabel(lbl_dist_y)
        ax3.legend()

    # 图4: 绩效指标汇总
    ax4 = axes[1, 1]
    ax4.axis("off")
    metrics_text = summary_title + "\n" + "=" * 26 + "\n\n" + "\n".join(summary_lines)
    ax4.text(0.1, 0.9, metrics_text, transform=ax4.transAxes,
             fontsize=11, verticalalignment="top")

    plt.tight_layout()

    if save_path is None:
        save_path = OUTPUT_DIR / "backtest_report.png"
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"回测图已保存: {save_path}")

    return str(save_path)


def plot_prediction_results(
    actual: np.ndarray,
    predicted: np.ndarray,
    dates: Optional[np.ndarray] = None,
    title: str = "收益率预测 vs 实际",
    save_path: Optional[Path] = None,
) -> str:
    """
    绘制预测 vs 实际对比图。
    """
    if _USE_CJK:
        lbl_actual, lbl_predicted = "实际值", "预测值"
        lbl_yield_change = "收益率变动"
        lbl_error_ylabel, lbl_error_xlabel = "预测误差", "时间"
        if title == "收益率预测 vs 实际":
            title = "收益率预测 vs 实际"
    else:
        lbl_actual, lbl_predicted = "Actual", "Predicted"
        lbl_yield_change = "Yield Change"
        lbl_error_ylabel, lbl_error_xlabel = "Prediction Error", "Time"
        if title == "收益率预测 vs 实际":
            title = "Yield: Predicted vs Actual"

    fig, axes = plt.subplots(2, 1, figsize=(12, 8))
    fig.suptitle(title, fontsize=14, fontweight="bold")

    x = dates if dates is not None else range(len(actual))

    # 子图1: 实际 vs 预测
    ax1 = axes[0]
    ax1.plot(x, actual.flatten(), label=lbl_actual, linewidth=1.2, alpha=0.8)
    ax1.plot(x, predicted.flatten(), label=lbl_predicted, linewidth=1.2, alpha=0.8)
    ax1.set_ylabel(lbl_yield_change)
    ax1.legend(loc="upper right")
    ax1.grid(True, alpha=0.3)

    # 子图2: 预测误差
    ax2 = axes[1]
    errors = (actual - predicted).flatten()
    ax2.bar(x, errors, color=["#d62728" if e < 0 else "#2ca02c" for e in errors],
            alpha=0.6, width=0.8)
    ax2.axhline(y=0, color="black", linestyle="-", alpha=0.3)
    ax2.set_ylabel(lbl_error_ylabel)
    ax2.set_xlabel(lbl_error_xlabel)
    ax2.grid(True, alpha=0.3)

    if dates is not None and len(dates) > 1:
        for ax in axes:
            ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
            ax.xaxis.set_major_locator(mdates.MonthLocator(interval=3))

    plt.tight_layout()

    if save_path is None:
        save_path = OUTPUT_DIR / "prediction_vs_actual.png"
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"预测对比图已保存: {save_path}")

    return str(save_path)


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
    print("  回测系统模块")
    print("=" * 55)

    # 模拟数据和信号
    rng = np.random.default_rng(42)
    n_days = 500
    prices = 100 + np.cumsum(rng.normal(0, 0.2, n_days))
    prices = np.clip(prices, 80, 120)

    # 模拟信号: 约 1/3 买入, 1/3 卖出, 1/3 持有
    signals = rng.choice([1, -1, 0], size=n_days, p=[0.15, 0.15, 0.7])

    # 运行回测
    result = run_backtest(prices, signals)

    # 生成图表
    plot_backtest_results(result)
    print(f"\n回测图表已保存至: {OUTPUT_DIR}")
