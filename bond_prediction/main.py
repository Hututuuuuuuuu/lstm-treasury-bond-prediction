#!/usr/bin/env python
"""
债券收益率预测与投资策略 - 主流程
====================================
完整流水线: 数据采集 → 预处理 → 模型训练 → 信号生成 → 回测 → 报告

用法:
    python main.py                    # 运行完整流水线
    python main.py --step fetch       # 仅运行数据采集
    python main.py --step preprocess  # 仅运行数据预处理
    python main.py --step train       # 仅运行模型训练
    python main.py --step backtest    # 仅运行回测
    python main.py --mock             # 使用模拟数据
    python main.py --live             # 尝试真实数据源
"""

import argparse
import logging
import sys
from datetime import datetime
from pathlib import Path

from config import (
    print_config, OUTPUT_DIR, MODEL_DIR, DATA_DIR,
    DEFAULT_HORIZON, PREDICT_HORIZONS,
)

logger = logging.getLogger(__name__)


def setup_logging(log_dir: Path = None):
    """配置日志"""
    if log_dir is None:
        log_dir = Path(__file__).parent / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)

    log_file = log_dir / f"run_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)-7s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        handlers=[
            logging.FileHandler(log_file, encoding="utf-8"),
            logging.StreamHandler(sys.stdout),
        ],
    )
    logger.info(f"日志文件: {log_file}")


def step_fetch(use_mock: bool = False):
    """Step 1: 数据采集 (默认使用真实数据，不可用时降级为模拟)"""
    from data_fetch import fetch_all_data
    print("\n" + "=" * 55)
    print("  Step 1/5: 数据采集")
    print("=" * 55)
    data = fetch_all_data(use_mock=use_mock, save_raw=True)
    print(f"  ✓ 国债数据:  {len(data['treasury'])} 条")
    print(f"  ✓ 可转债数据: {len(data['convertible'])} 条")
    return data


def step_preprocess():
    """Step 2: 数据清洗 & 特征工程"""
    from data_fetch import load_raw_data
    from preprocess import run_preprocessing_pipeline
    print("\n" + "=" * 55)
    print("  Step 2/5: 数据清洗 & 特征工程")
    print("=" * 55)

    data = load_raw_data()
    if "treasury" not in data:
        logger.error("未找到原始数据，请先运行数据采集: python main.py --step fetch")
        return None

    featured = run_preprocessing_pipeline(data["treasury"], save_intermediate=True)
    print(f"  ✓ 特征数: {len(featured.columns)}")
    print(f"  ✓ 样本数: {len(featured)}")
    return featured


def step_train(horizon: int = DEFAULT_HORIZON, multi: bool = False):
    """Step 3: 模型训练"""
    from data_fetch import load_raw_data
    from preprocess import run_preprocessing_pipeline, prepare_model_data
    from model_train import train_and_evaluate, run_multi_horizon_training
    print("\n" + "=" * 55)
    print("  Step 3/5: LSTM 模型训练")
    print("=" * 55)

    # 加载并预处理
    data = load_raw_data()
    if "treasury" not in data:
        logger.error("未找到原始数据，请先运行数据采集")
        return None

    featured = run_preprocessing_pipeline(data["treasury"], save_intermediate=True)

    if multi:
        # 多周期训练
        results = {}
        for h in PREDICT_HORIZONS:
            model_data = prepare_model_data(featured, horizon=h)
            result = train_and_evaluate(model_data, horizon=h)
            results[h] = result
        return results
    else:
        model_data = prepare_model_data(featured, horizon=horizon)
        result = train_and_evaluate(model_data, horizon=horizon)
        print(f"\n  ✓ MAE:  {result['metrics']['mae']:.6f}")
        print(f"  ✓ RMSE: {result['metrics']['rmse']:.6f}")
        print(f"  ✓ R²:   {result['metrics']['r2']:.4f}")
        print(f"  ✓ 方向准确率: {result['metrics']['direction_accuracy']:.2%}")
        return result


def step_backtest(horizon: int = DEFAULT_HORIZON):
    """Step 4 & 5: 信号生成 & 回测"""
    from data_fetch import load_raw_data
    from preprocess import run_preprocessing_pipeline, prepare_model_data
    from model_train import train_and_evaluate
    from strategy import BondTradingSignalGenerator, generate_signal_report
    from backtest import run_backtest, plot_backtest_results, plot_prediction_results
    print("\n" + "=" * 55)
    print("  Step 4/5: 信号生成 & Step 5/5: 回测")
    print("=" * 55)

    # 准备数据 & 训练模型
    data = load_raw_data()
    if "treasury" not in data:
        logger.error("未找到原始数据")
        return None

    featured = run_preprocessing_pipeline(data["treasury"], save_intermediate=True)
    model_data = prepare_model_data(featured, horizon=horizon)

    # 检查是否有已保存模型
    model_path = MODEL_DIR / f"lstm_bond_h{horizon}.pt"
    if model_path.exists():
        logger.info(f"加载已有模型: {model_path}")
        from model_train import LSTMTrainer
        trainer = LSTMTrainer.load_model(model_path)
        # 需要重建 test_loader 来获取预测
        import torch
        from torch.utils.data import DataLoader, TensorDataset
        test_dataset = TensorDataset(
            torch.tensor(model_data["X_test"], dtype=torch.float32),
            torch.tensor(model_data["y_test"], dtype=torch.float32),
        )
        test_loader = DataLoader(test_dataset, batch_size=32)
        y_pred_norm = trainer.predict(test_loader)
        y_pred = model_data["scaler_y"].inverse_transform(y_pred_norm)
        y_test = model_data["scaler_y"].inverse_transform(model_data["y_test"])
    else:
        logger.info("训练新模型...")
        result = train_and_evaluate(model_data, horizon=horizon)
        y_pred = result["y_pred"]
        y_test = result["y_test"]

    # 生成信号
    print("\n--- 信号生成 ---")
    generator = BondTradingSignalGenerator()
    signals_df = generator.generate_signals(
        predictions=y_pred.flatten(),
        actuals=y_test.flatten(),
        dates=model_data.get("test_dates"),
    )
    print(generate_signal_report(signals_df))

    # 回测: 需要价格数据
    # 从 featured 中获取测试集价格
    test_dates = model_data.get("test_dates")
    if test_dates is not None and len(test_dates) > 0:
        featured_test = featured[featured["date"].isin(test_dates)]
        if "price" in featured_test.columns and len(featured_test) > 0:
            prices = featured_test["price"].values
            signals = signals_df["signal"].values

            # 对齐长度
            min_len = min(len(prices), len(signals))
            prices = prices[:min_len]
            signals = signals[:min_len]
            dates = test_dates[:min_len]

            print("\n--- 回测 ---")
            result = run_backtest(prices, signals, dates)

            # 可视化
            plot_backtest_results(result, dates)
            plot_prediction_results(
                y_test[:min_len], y_pred[:min_len], dates,
                title=f"{horizon}日收益率预测 vs 实际",
            )
        else:
            logger.warning("缺少价格数据，跳过回测")
    else:
        logger.warning("缺少日期数据，跳过回测")

    print(f"\n所有输出文件已保存至: {OUTPUT_DIR}")
    return signals_df


def run_full_pipeline(use_mock: bool = False, horizon: int = DEFAULT_HORIZON):
    """运行完整流水线"""
    print("\n" + "█" * 55)
    print("█  债券收益率预测 & 投资策略系统")
    print("█  Bond Yield Prediction & Investment Strategy")
    print("█" * 55)
    print_config()

    start_time = datetime.now()

    # Step 1: 数据采集
    step_fetch(use_mock)

    # Step 2: 预处理
    featured = step_preprocess()
    if featured is None:
        return

    # Step 3: 模型训练
    train_result = step_train(horizon)

    # Step 4 & 5: 回测
    backtest_result = step_backtest(horizon)

    elapsed = datetime.now() - start_time
    print("\n" + "=" * 55)
    print(f"  流水线完成! 总耗时: {elapsed}")
    print("=" * 55)
    print(f"  数据目录: {DATA_DIR}")
    print(f"  模型目录: {MODEL_DIR}")
    print(f"  输出目录: {OUTPUT_DIR}")
    print("=" * 55)


# ============================================================
# CLI 入口
# ============================================================

def main():
    parser = argparse.ArgumentParser(
        description="债券收益率预测与投资策略系统",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  python main.py                    运行完整流水线
  python main.py --step fetch       仅数据采集
  python main.py --step preprocess  仅数据预处理
  python main.py --step train       仅模型训练
  python main.py --step backtest    仅回测
  python main.py --multi-horizon    多周期预测
  python main.py --live             尝试真实数据源
        """,
    )
    parser.add_argument(
        "--step", choices=["fetch", "preprocess", "train", "backtest"],
        help="仅运行指定步骤",
    )
    parser.add_argument(
        "--horizon", type=int, default=DEFAULT_HORIZON,
        choices=[1, 5, 10], help=f"预测周期 (默认: {DEFAULT_HORIZON})",
    )
    parser.add_argument(
        "--multi-horizon", action="store_true",
        help="运行多周期预测 (1/5/10日)",
    )
    parser.add_argument(
        "--mock", action="store_true", default=False,
        help="强制使用模拟数据 (跳过真实数据源)",
    )
    parser.add_argument(
        "--live", action="store_true",
        help="尝试真实数据源",
    )

    args = parser.parse_args()
    setup_logging()

    use_mock = args.mock

    if args.step == "fetch":
        step_fetch(use_mock)
    elif args.step == "preprocess":
        step_preprocess()
    elif args.step == "train":
        step_train(args.horizon, multi=args.multi_horizon)
    elif args.step == "backtest":
        step_backtest(args.horizon)
    else:
        run_full_pipeline(use_mock, args.horizon)


if __name__ == "__main__":
    main()
