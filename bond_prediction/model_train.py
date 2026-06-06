"""
LSTM 债券收益率预测模型
========================
基于 PyTorch 实现 LSTM 模型，预测未来 n 天国债收益率变动。

架构:
  LSTM(hidden_size, num_layers) → Dropout → Linear → 预测值

支持:
  - 早停 (Early Stopping)
  - 学习率调度 (ReduceLROnPlateau)
  - 模型保存/加载
  - 多步预测 (1日/5日/10日)
"""

import logging
import json
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from config import (
    LSTM_HIDDEN_SIZE, LSTM_NUM_LAYERS, LSTM_DROPOUT,
    BATCH_SIZE, EPOCHS, LEARNING_RATE, WEIGHT_DECAY,
    EARLY_STOPPING_PATIENCE, SEQUENCE_LENGTH,
    PREDICT_HORIZONS, DEFAULT_HORIZON,
    MODEL_DIR, OUTPUT_DIR, PREDICTIONS_FILE,
)

logger = logging.getLogger(__name__)

# 设备选择
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ============================================================
# LSTM 模型定义
# ============================================================

class BondYieldLSTM(nn.Module):
    """
    债券收益率预测 LSTM 模型。

    Parameters
    ----------
    input_size : int
        输入特征维度
    hidden_size : int
        LSTM 隐藏层大小
    num_layers : int
        LSTM 层数
    dropout : float
        Dropout 概率
    """

    def __init__(
        self,
        input_size: int,
        hidden_size: int = LSTM_HIDDEN_SIZE,
        num_layers: int = LSTM_NUM_LAYERS,
        dropout: float = LSTM_DROPOUT,
    ):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers

        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_size, 1)

        # 初始化权重
        self._init_weights()

    def _init_weights(self):
        for name, param in self.lstm.named_parameters():
            if "weight_ih" in name:
                nn.init.xavier_uniform_(param.data)
            elif "weight_hh" in name:
                nn.init.orthogonal_(param.data)
            elif "bias" in name:
                param.data.fill_(0)
                # 遗忘门偏置初始化为 1 (有助于长序列记忆)
                n = param.size(0)
                param.data[n // 4:n // 2].fill_(1)

        nn.init.xavier_uniform_(self.fc.weight)
        nn.init.zeros_(self.fc.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        x : Tensor shape (batch, seq_len, input_size)

        Returns
        -------
        Tensor shape (batch, 1) — 预测的收益率变动
        """
        lstm_out, (h_n, c_n) = self.lstm(x)
        # 使用最后时间步的输出
        last_out = lstm_out[:, -1, :]
        last_out = self.dropout(last_out)
        out = self.fc(last_out)
        return out


# ============================================================
# 训练器
# ============================================================

class LSTMTrainer:
    """LSTM 模型训练器，封装训练/验证/测试逻辑。"""

    def __init__(
        self,
        model: nn.Module,
        device: torch.device = DEVICE,
        learning_rate: float = LEARNING_RATE,
        weight_decay: float = WEIGHT_DECAY,
        patience: int = EARLY_STOPPING_PATIENCE,
    ):
        self.model = model.to(device)
        self.device = device
        self.patience = patience

        self.criterion = nn.MSELoss()
        self.optimizer = optim.Adam(
            model.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay,
        )
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, mode="min", factor=0.5, patience=5
        )

        # 记录
        self.train_losses: list[float] = []
        self.val_losses: list[float] = []
        self.best_val_loss = float("inf")
        self.best_epoch = 0
        self.epochs_trained = 0

    def train(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
        epochs: int = EPOCHS,
        verbose: bool = True,
    ) -> dict:
        """
        训练模型，带早停。

        Returns
        -------
        dict 训练历史
        """
        patience_counter = 0

        for epoch in range(1, epochs + 1):
            # --- 训练阶段 ---
            self.model.train()
            train_loss = 0.0
            for X_batch, y_batch in train_loader:
                X_batch = X_batch.to(self.device)
                y_batch = y_batch.to(self.device)

                self.optimizer.zero_grad()
                pred = self.model(X_batch)
                loss = self.criterion(pred, y_batch)
                loss.backward()
                # 梯度裁剪
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                self.optimizer.step()

                train_loss += loss.item() * X_batch.size(0)

            train_loss /= len(train_loader.dataset)
            self.train_losses.append(train_loss)

            # --- 验证阶段 ---
            val_loss = self._evaluate(val_loader)
            self.val_losses.append(val_loss)

            self.scheduler.step(val_loss)

            if verbose and (epoch % 10 == 0 or epoch == 1):
                lr = self.optimizer.param_groups[0]["lr"]
                logger.info(
                    f"Epoch {epoch:4d}/{epochs} | "
                    f"Train Loss: {train_loss:.6f} | "
                    f"Val Loss: {val_loss:.6f} | "
                    f"LR: {lr:.2e}"
                )

            # --- 早停 ---
            if val_loss < self.best_val_loss:
                self.best_val_loss = val_loss
                self.best_epoch = epoch
                patience_counter = 0
                # 保存最佳模型
                self._save_checkpoint()
            else:
                patience_counter += 1
                if patience_counter >= self.patience:
                    logger.info(f"早停于 Epoch {epoch} (最佳: {self.best_epoch})")
                    break

        self.epochs_trained = epoch

        # 恢复最佳模型
        self._load_best_model()

        history = {
            "train_losses": self.train_losses,
            "val_losses": self.val_losses,
            "best_epoch": self.best_epoch,
            "best_val_loss": self.best_val_loss,
            "epochs_trained": self.epochs_trained,
        }
        return history

    def _evaluate(self, loader: DataLoader) -> float:
        """计算数据集的平均损失"""
        self.model.eval()
        total_loss = 0.0
        with torch.no_grad():
            for X_batch, y_batch in loader:
                X_batch = X_batch.to(self.device)
                y_batch = y_batch.to(self.device)
                pred = self.model(X_batch)
                loss = self.criterion(pred, y_batch)
                total_loss += loss.item() * X_batch.size(0)
        return total_loss / len(loader.dataset)

    def predict(self, loader: DataLoader) -> np.ndarray:
        """生成预测值"""
        self.model.eval()
        predictions = []
        with torch.no_grad():
            for X_batch, _ in loader:
                X_batch = X_batch.to(self.device)
                pred = self.model(X_batch)
                predictions.append(pred.cpu().numpy())
        return np.vstack(predictions)

    def save_model(self, filepath: Path) -> None:
        """保存完整模型"""
        torch.save({
            "model_state_dict": self.model.state_dict(),
            "input_size": self.model.input_size,
            "hidden_size": self.model.hidden_size,
            "num_layers": self.model.num_layers,
            "train_losses": self.train_losses,
            "val_losses": self.val_losses,
            "best_val_loss": self.best_val_loss,
        }, filepath)
        logger.info(f"模型已保存: {filepath}")

    @classmethod
    def load_model(cls, filepath: Path, device: torch.device = DEVICE) -> "LSTMTrainer":
        """加载模型"""
        checkpoint = torch.load(filepath, map_location=device, weights_only=False)
        model = BondYieldLSTM(
            input_size=checkpoint["input_size"],
            hidden_size=checkpoint["hidden_size"],
            num_layers=checkpoint["num_layers"],
        )
        model.load_state_dict(checkpoint["model_state_dict"])
        trainer = cls(model, device)
        trainer.train_losses = checkpoint.get("train_losses", [])
        trainer.val_losses = checkpoint.get("val_losses", [])
        trainer.best_val_loss = checkpoint.get("best_val_loss", float("inf"))
        logger.info(f"模型已加载: {filepath}")
        return trainer

    def _save_checkpoint(self) -> None:
        """内部保存检查点"""
        self._best_state = {
            k: v.cpu().clone() for k, v in self.model.state_dict().items()
        }

    def _load_best_model(self) -> None:
        """恢复最佳模型权重"""
        if hasattr(self, "_best_state"):
            self.model.load_state_dict(self._best_state)


# ============================================================
# 完整训练 & 评估流水线
# ============================================================

def train_and_evaluate(
    model_data: dict,
    horizon: int = DEFAULT_HORIZON,
    epochs: int = EPOCHS,
    batch_size: int = BATCH_SIZE,
    save_model: bool = True,
) -> dict:
    """
    完整的模型训练和评估流程。

    Parameters
    ----------
    model_data : dict
        preprocess.prepare_model_data() 返回的数据字典
    horizon : int
        预测周期 (1, 5, 或 10 天)
    epochs : int
        最大训练轮数
    batch_size : int
        批量大小
    save_model : bool
        是否保存模型

    Returns
    -------
    dict 包含模型、训练历史、评估指标、预测值
    """
    logger.info(f"=" * 55)
    logger.info(f"LSTM 模型训练 - {horizon}日收益率预测")
    logger.info(f"=" * 55)
    logger.info(f"设备: {DEVICE}")

    input_size = model_data["X_train"].shape[2]
    logger.info(f"输入特征维度: {input_size}")

    # 构建 DataLoader
    train_dataset = TensorDataset(
        torch.tensor(model_data["X_train"], dtype=torch.float32),
        torch.tensor(model_data["y_train"], dtype=torch.float32),
    )
    val_dataset = TensorDataset(
        torch.tensor(model_data["X_val"], dtype=torch.float32),
        torch.tensor(model_data["y_val"], dtype=torch.float32),
    )
    test_dataset = TensorDataset(
        torch.tensor(model_data["X_test"], dtype=torch.float32),
        torch.tensor(model_data["y_test"], dtype=torch.float32),
    )

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=False)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    # 创建模型
    model = BondYieldLSTM(input_size=input_size)
    logger.info(f"模型参数量: {sum(p.numel() for p in model.parameters()):,}")

    # 训练
    trainer = LSTMTrainer(model, device=DEVICE)
    history = trainer.train(train_loader, val_loader, epochs=epochs)

    # 预测 (标准化空间)
    y_pred_norm = trainer.predict(test_loader)

    # 反标准化
    scaler_y = model_data["scaler_y"]
    y_test_actual = scaler_y.inverse_transform(model_data["y_test"])
    y_pred_actual = scaler_y.inverse_transform(y_pred_norm)

    # 评估指标
    metrics = _compute_metrics(y_test_actual, y_pred_actual)
    logger.info(f"测试集评估: MAE={metrics['mae']:.6f}, "
                f"RMSE={metrics['rmse']:.6f}, R²={metrics['r2']:.4f}")

    # 保存模型
    if save_model:
        model_path = MODEL_DIR / f"lstm_bond_h{horizon}.pt"
        trainer.save_model(model_path)

    # 保存预测结果
    predictions_df = _save_predictions(
        model_data, y_test_actual, y_pred_actual, horizon
    )

    result = {
        "trainer": trainer,
        "model": model,
        "history": history,
        "metrics": metrics,
        "y_test": y_test_actual,
        "y_pred": y_pred_actual,
        "predictions_df": predictions_df,
        "horizon": horizon,
    }

    return result


def _compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """计算回归评估指标"""
    y_true = y_true.flatten()
    y_pred = y_pred.flatten()

    mae = mean_absolute_error(y_true, y_pred)
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_true, y_pred)

    # MAPE
    mask = np.abs(y_true) > 1e-8
    if mask.sum() > 0:
        mape = np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100
    else:
        mape = np.nan

    # 方向准确率
    dir_true = np.sign(y_true)
    dir_pred = np.sign(y_pred)
    direction_accuracy = np.mean(dir_true == dir_pred)

    return {
        "mae": mae,
        "mse": mse,
        "rmse": rmse,
        "r2": r2,
        "mape": mape,
        "direction_accuracy": direction_accuracy,
    }


def _save_predictions(
    model_data: dict,
    y_test: np.ndarray,
    y_pred: np.ndarray,
    horizon: int,
) -> pd.DataFrame:
    """保存预测结果到 CSV"""
    df = pd.DataFrame({
        "date": model_data.get("test_dates", range(len(y_test))),
        "actual": y_test.flatten(),
        "predicted": y_pred.flatten(),
        "error": (y_test - y_pred).flatten(),
        "horizon": horizon,
    })
    df["abs_error"] = df["error"].abs()
    df["direction_correct"] = np.sign(df["actual"]) == np.sign(df["predicted"])

    fpath = OUTPUT_DIR / f"predictions_h{horizon}.csv"
    df.to_csv(fpath, index=False, encoding="utf-8-sig")
    logger.info(f"预测结果已保存: {fpath}")
    return df


# ============================================================
# 多周期预测
# ============================================================

def run_multi_horizon_training(
    model_data: dict,
    horizons: list[int] = None,
    epochs: int = EPOCHS,
) -> dict[int, dict]:
    """
    对多个预测周期分别训练模型。

    Returns
    -------
    dict[horizon, result] 每个周期的完整结果
    """
    if horizons is None:
        horizons = PREDICT_HORIZONS

    results = {}
    for h in horizons:
        logger.info(f"\n{'='*55}")
        logger.info(f"  训练 {h} 日预测模型")
        logger.info(f"{'='*55}")
        result = train_and_evaluate(model_data, horizon=h, epochs=epochs)
        results[h] = result

    # 汇总比较
    _print_comparison(results)
    return results


def _print_comparison(results: dict[int, dict]) -> None:
    """打印多周期预测比较"""
    print("\n" + "=" * 70)
    print("  多周期预测模型比较")
    print("=" * 70)
    print(f"{'周期':<8} {'MAE':>10} {'RMSE':>10} {'R²':>10} {'方向准确率':>12}")
    print("-" * 70)
    for h, r in results.items():
        m = r["metrics"]
        print(f"{h}天     {m['mae']:>10.6f} {m['rmse']:>10.6f} "
              f"{m['r2']:>10.4f} {m['direction_accuracy']:>10.2%}")
    print("=" * 70)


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
    print("  LSTM 债券收益率预测模型")
    print("=" * 55)

    # 导入数据 & 预处理
    from data_fetch import fetch_all_data
    from preprocess import run_preprocessing_pipeline, prepare_model_data

    # 1. 获取数据
    data = fetch_all_data(use_mock=True, save_raw=False)
    df = data["treasury"]

    # 2. 预处理
    featured = run_preprocessing_pipeline(df, save_intermediate=True)

    # 3. 准备模型数据
    model_data = prepare_model_data(featured, horizon=DEFAULT_HORIZON)

    # 4. 训练
    result = train_and_evaluate(model_data, horizon=DEFAULT_HORIZON, epochs=50)

    print(f"\n[训练完成]")
    print(f"  最佳验证损失: {result['history']['best_val_loss']:.6f}")
    print(f"  测试 MAE:     {result['metrics']['mae']:.6f}")
    print(f"  测试 RMSE:    {result['metrics']['rmse']:.6f}")
    print(f"  测试 R²:      {result['metrics']['r2']:.4f}")
    print(f"  方向准确率:   {result['metrics']['direction_accuracy']:.2%}")
