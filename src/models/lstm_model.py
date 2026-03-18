"""
lstm_model.py - LSTM Neural Network for RUL Prediction
LSTM长短期记忆网络用于RUL预测

Why LSTM for RUL? (为什么用LSTM做RUL预测?)
LSTM is designed to model sequential dependencies in time series data.
LSTM专为时间序列数据中的序列依赖性建模而设计。

Key Concepts (核心概念):

1. LSTM Cell (LSTM单元):
   Unlike vanilla RNN, LSTM has a "cell state" (细胞状态) that acts as a
   conveyor belt for information. Three gates control information flow:
   - Forget gate (遗忘门): Decides what to discard from cell state
   - Input gate (输入门): Decides what new information to store
   - Output gate (输出门): Decides what to output based on cell state
   
   This solves the vanishing gradient problem (梯度消失问题) that plagued
   vanilla RNNs, allowing LSTM to learn long-range dependencies.

2. Sequence Input (序列输入):
   Input shape: (batch_size, sequence_length, num_features)
   - sequence_length: Number of past time steps to look at (回看的时间步数)
   - num_features: Number of sensor readings per time step (每个时间步的特征数)

3. Many-to-One Architecture (多对一架构):
   We feed a sequence of sensor readings and predict a single RUL value.
   输入传感器读数序列，预测单个RUL值。
   Only the LAST hidden state is used for prediction.
   仅使用最后一个隐藏状态进行预测。

Interview Talking Point (面试话术):
"The LSTM model takes raw normalized sensor sequences as input, eliminating
 the need for manual rolling/trend features. The model learns to extract
 temporal patterns automatically. We use a 2-layer LSTM with dropout for
 regularization, followed by fully connected layers for regression."
"""

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from typing import Dict, List, Tuple, Optional
import os
import json


# ============================================================
# Custom Dataset for Sequence Data
# 用于序列数据的自定义数据集
# ============================================================
class CMAPSSSequenceDataset(Dataset):
    """
    PyTorch Dataset for C-MAPSS time series sequences.
    C-MAPSS时间序列序列的PyTorch数据集

    Converts tabular data into overlapping sequences:
    将表格数据转换为重叠序列：

    Engine 1: [c1, c2, c3, c4, c5, c6, ...]
    Sequences: [c1,c2,c3] → RUL_3
               [c2,c3,c4] → RUL_4
               [c3,c4,c5] → RUL_5
               ...

    Each sequence is a sliding window of sensor readings,
    and the target is the RUL at the LAST cycle in the window.
    每个序列是传感器读数的滑动窗口，目标是窗口中最后一个周期的RUL
    """

    def __init__(
        self,
        df: pd.DataFrame,
        feature_cols: List[str],
        sequence_length: int = 30,
        target_col: str = "rul",
    ):
        """
        Args:
            df: DataFrame with features, engine_id, cycle, and target
            feature_cols: Columns to use as features
            sequence_length: Number of time steps in each sequence
            target_col: Target column name
        """
        self.sequence_length = sequence_length
        self.sequences = []
        self.targets = []

        # Build sequences for each engine separately
        # 为每台发动机单独构建序列
        for engine_id in df["engine_id"].unique():
            engine_data = df[df["engine_id"] == engine_id].sort_values("cycle")

            features = engine_data[feature_cols].values  # (T, F)
            target = engine_data[target_col].values       # (T,)

            # Create sliding windows
            # 创建滑动窗口
            for i in range(len(features)):
                # Start index for this sequence
                start = max(0, i - sequence_length + 1)
                seq = features[start : i + 1]

                # Pad with zeros if sequence is shorter than required
                # 如果序列短于要求长度，用零填充
                if len(seq) < sequence_length:
                    padding = np.zeros(
                        (sequence_length - len(seq), features.shape[1])
                    )
                    seq = np.vstack([padding, seq])

                self.sequences.append(seq)
                self.targets.append(target[i])

        self.sequences = np.array(self.sequences, dtype=np.float32)
        self.targets = np.array(self.targets, dtype=np.float32)

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, idx):
        return (
            torch.FloatTensor(self.sequences[idx]),
            torch.FloatTensor([self.targets[idx]]),
        )


# ============================================================
# LSTM Network Architecture
# LSTM网络架构
# ============================================================
class LSTMNetwork(nn.Module):
    """
    LSTM-based neural network for RUL regression.
    基于LSTM的RUL回归神经网络

    Architecture (架构):
    Input → LSTM (multi-layer) → Dropout → FC → ReLU → FC → Output
    
    Design Decisions (设计决策):
    - 2-layer LSTM: Captures hierarchical temporal patterns (捕获层级时间模式)
    - Dropout between layers: Regularization (正则化防止过拟合)
    - ReLU activation: Non-linearity in FC layers (全连接层中的非线性)
    - No activation on output: Regression output can be any non-negative value
      输出层无激活函数：回归输出可以是任何非负值
    """

    def __init__(
        self,
        input_size: int,
        hidden_size: int = 64,
        num_layers: int = 2,
        dropout: float = 0.3,
        bidirectional: bool = False,
    ):
        """
        Args:
            input_size: Number of input features per time step (每时间步的输入特征数)
            hidden_size: LSTM hidden state dimension (LSTM隐藏状态维度)
            num_layers: Number of stacked LSTM layers (堆叠的LSTM层数)
            dropout: Dropout rate between LSTM layers (LSTM层间的Dropout率)
            bidirectional: Use bidirectional LSTM (是否使用双向LSTM)
        """
        super().__init__()

        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.bidirectional = bidirectional
        self.num_directions = 2 if bidirectional else 1

        # LSTM layers
        # dropout only applies between LSTM layers (not after the last one)
        # dropout仅在LSTM层之间应用（不在最后一层之后）
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,     # Input: (batch, seq, feature) not (seq, batch, feature)
            dropout=dropout if num_layers > 1 else 0,
            bidirectional=bidirectional,
        )

        # Fully connected layers for regression
        # 用于回归的全连接层
        fc_input_size = hidden_size * self.num_directions
        self.fc = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(fc_input_size, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        前向传播

        Args:
            x: Input tensor of shape (batch, seq_length, input_size)

        Returns:
            Predicted RUL of shape (batch, 1)
        """
        # LSTM forward pass
        # lstm_out shape: (batch, seq_length, hidden_size * num_directions)
        # h_n shape: (num_layers * num_directions, batch, hidden_size)
        lstm_out, (h_n, c_n) = self.lstm(x)

        # Use the output at the LAST time step
        # 使用最后一个时间步的输出
        # This captures the model's understanding of the full sequence
        # 这捕获了模型对完整序列的理解
        if self.bidirectional:
            # Concatenate forward and backward last hidden states
            # 拼接前向和后向的最后隐藏状态
            last_output = torch.cat(
                [h_n[-2, :, :], h_n[-1, :, :]], dim=1
            )
        else:
            last_output = h_n[-1, :, :]  # Shape: (batch, hidden_size)

        # Pass through FC layers for regression
        out = self.fc(last_output)
        return out


# ============================================================
# LSTM Trainer / Predictor
# LSTM训练器/预测器
# ============================================================
class LSTMRULPredictor:
    """
    High-level LSTM trainer and predictor for RUL estimation.
    用于RUL估计的高级LSTM训练器和预测器

    Wraps the LSTMNetwork with training loop, early stopping,
    learning rate scheduling, and prediction utilities.
    封装LSTMNetwork，包含训练循环、早停、学习率调度和预测工具
    """

    def __init__(self, config: dict):
        """
        Args:
            config: Full configuration dictionary
        """
        self.config = config
        lstm_cfg = config["lstm"]

        self.sequence_length = lstm_cfg["sequence_length"]
        self.hidden_size = lstm_cfg["hidden_size"]
        self.num_layers = lstm_cfg["num_layers"]
        self.dropout = lstm_cfg["dropout"]
        self.bidirectional = lstm_cfg.get("bidirectional", False)

        self.batch_size = lstm_cfg["batch_size"]
        self.epochs = lstm_cfg["epochs"]
        self.lr = lstm_cfg["learning_rate"]
        self.weight_decay = lstm_cfg.get("weight_decay", 0.0001)
        self.patience = lstm_cfg.get("patience", 10)

        # Device selection: GPU if available (设备选择：如有GPU则使用GPU)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"[LSTM] Using device: {self.device}")

        self.model: Optional[LSTMNetwork] = None
        self.feature_cols: Optional[List[str]] = None

    def _build_model(self, input_size: int) -> LSTMNetwork:
        """Build and return LSTM model. 构建并返回LSTM模型"""
        model = LSTMNetwork(
            input_size=input_size,
            hidden_size=self.hidden_size,
            num_layers=self.num_layers,
            dropout=self.dropout,
            bidirectional=self.bidirectional,
        )
        return model.to(self.device)

    def train(
        self,
        train_df: pd.DataFrame,
        feature_cols: List[str],
        val_split: float = 0.2,
    ) -> Dict[str, list]:
        """
        Train LSTM model with early stopping and LR scheduling.
        使用早停和学习率调度训练LSTM模型

        Training Loop Details (训练循环细节):
        1. Split data by engine_id (按发动机ID切分数据)
        2. Create sequence datasets (创建序列数据集)
        3. For each epoch:
           a. Forward pass → compute loss (前向传播 → 计算损失)
           b. Backward pass → update weights (反向传播 → 更新权重)
           c. Validate → check early stopping (验证 → 检查早停)
           d. Adjust learning rate (调整学习率)

        Args:
            train_df: Training dataframe
            feature_cols: Feature columns (only raw sensor + op_settings for LSTM)
            val_split: Validation split ratio

        Returns:
            Training history
        """
        self.feature_cols = feature_cols
        input_size = len(feature_cols)

        # Build model
        self.model = self._build_model(input_size)

        # Split by engine
        engine_ids = train_df["engine_id"].unique()
        n_val = max(1, int(len(engine_ids) * val_split))
        np.random.seed(42)
        val_engines = np.random.choice(engine_ids, size=n_val, replace=False)

        train_data = train_df[~train_df["engine_id"].isin(val_engines)]
        val_data = train_df[train_df["engine_id"].isin(val_engines)]

        # Create datasets and dataloaders
        # 创建数据集和数据加载器
        train_dataset = CMAPSSSequenceDataset(
            train_data, feature_cols, self.sequence_length
        )
        val_dataset = CMAPSSSequenceDataset(
            val_data, feature_cols, self.sequence_length
        )

        train_loader = DataLoader(
            train_dataset,
            batch_size=self.batch_size,
            shuffle=True,    # Shuffle for training (训练时打乱顺序)
            num_workers=0,   # Windows compatibility
            pin_memory=True if self.device.type == "cuda" else False,
        )
        val_loader = DataLoader(
            val_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=0,
        )

        print(f"[LSTM] Train sequences: {len(train_dataset)}")
        print(f"[LSTM] Val sequences:   {len(val_dataset)}")
        print(f"[LSTM] Input size: {input_size}, Sequence length: {self.sequence_length}")
        print(f"[LSTM] Model parameters: {sum(p.numel() for p in self.model.parameters()):,}")

        # Loss function: MSE for regression
        # 损失函数：回归用MSE
        criterion = nn.MSELoss()

        # Optimizer: AdamW with weight decay (优化器：带权重衰减的AdamW)
        # AdamW separates weight decay from gradient updates — more principled
        # AdamW将权重衰减与梯度更新分离 — 更规范
        optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=self.lr,
            weight_decay=self.weight_decay,
        )

        # Learning rate scheduler: reduce LR when val loss plateaus
        # 学习率调度器：验证损失停滞时降低学习率
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="min",
            factor=0.5,
            patience=5,
            verbose=True,
        )

        # Training loop with early stopping
        # 带早停的训练循环
        history = {"train_loss": [], "val_loss": [], "lr": []}
        best_val_loss = float("inf")
        patience_counter = 0
        best_model_state = None

        for epoch in range(self.epochs):
            # --- Training phase ---
            self.model.train()
            train_losses = []

            for batch_x, batch_y in train_loader:
                batch_x = batch_x.to(self.device)
                batch_y = batch_y.to(self.device)

                # Forward pass (前向传播)
                predictions = self.model(batch_x)
                loss = criterion(predictions, batch_y)

                # Backward pass (反向传播)
                optimizer.zero_grad()  # Clear previous gradients (清除之前的梯度)
                loss.backward()        # Compute gradients (计算梯度)

                # Gradient clipping to prevent exploding gradients
                # 梯度裁剪防止梯度爆炸
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)

                optimizer.step()       # Update weights (更新权重)

                train_losses.append(loss.item())

            # --- Validation phase ---
            self.model.eval()
            val_losses = []

            with torch.no_grad():  # No gradient computation during validation (验证时不计算梯度)
                for batch_x, batch_y in val_loader:
                    batch_x = batch_x.to(self.device)
                    batch_y = batch_y.to(self.device)

                    predictions = self.model(batch_x)
                    loss = criterion(predictions, batch_y)
                    val_losses.append(loss.item())

            avg_train_loss = np.mean(train_losses)
            avg_val_loss = np.mean(val_losses)
            current_lr = optimizer.param_groups[0]["lr"]

            history["train_loss"].append(avg_train_loss)
            history["val_loss"].append(avg_val_loss)
            history["lr"].append(current_lr)

            # Update LR scheduler
            scheduler.step(avg_val_loss)

            # Print progress every 5 epochs
            if (epoch + 1) % 5 == 0 or epoch == 0:
                print(
                    f"  Epoch {epoch+1:3d}/{self.epochs} | "
                    f"Train Loss: {avg_train_loss:.4f} | "
                    f"Val Loss: {avg_val_loss:.4f} | "
                    f"LR: {current_lr:.6f}"
                )

            # Early stopping check (早停检查)
            if avg_val_loss < best_val_loss:
                best_val_loss = avg_val_loss
                patience_counter = 0
                best_model_state = self.model.state_dict().copy()
            else:
                patience_counter += 1
                if patience_counter >= self.patience:
                    print(f"\n[LSTM] Early stopping at epoch {epoch+1}")
                    break

        # Restore best model (恢复最佳模型)
        if best_model_state is not None:
            self.model.load_state_dict(best_model_state)

        # Convert loss to RMSE for consistency with XGBoost
        # 将损失转为RMSE以与XGBoost保持一致
        history["train_rmse"] = [np.sqrt(l) for l in history["train_loss"]]
        history["val_rmse"] = [np.sqrt(l) for l in history["val_loss"]]

        print(f"\n[LSTM] Training complete. Best val RMSE: {np.sqrt(best_val_loss):.4f}")

        return history

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        """
        Predict RUL for all rows in the dataframe.
        预测数据框中所有行的RUL

        Args:
            df: Dataframe with feature columns

        Returns:
            Array of predicted RUL values
        """
        self.model.eval()
        dataset = CMAPSSSequenceDataset(
            df, self.feature_cols, self.sequence_length
        )
        loader = DataLoader(dataset, batch_size=self.batch_size, shuffle=False)

        predictions = []
        with torch.no_grad():
            for batch_x, _ in loader:
                batch_x = batch_x.to(self.device)
                preds = self.model(batch_x)
                predictions.append(preds.cpu().numpy())

        predictions = np.concatenate(predictions, axis=0).flatten()
        return np.clip(predictions, 0, None)

    def predict_last_cycle(self, test_df: pd.DataFrame) -> np.ndarray:
        """
        Predict RUL at the last observed cycle of each test engine.
        预测每台测试发动机最后观测周期的RUL

        For LSTM, we need the full sequence up to the last cycle.
        对于LSTM，我们需要直到最后一个周期的完整序列

        Args:
            test_df: Test dataframe

        Returns:
            Array of RUL predictions (one per engine)
        """
        self.model.eval()
        predictions = []

        for engine_id in sorted(test_df["engine_id"].unique()):
            engine_data = test_df[test_df["engine_id"] == engine_id].sort_values("cycle")
            features = engine_data[self.feature_cols].values

            # Take the last sequence_length steps (or pad if shorter)
            # 取最后sequence_length个时间步（如果不足则填充）
            if len(features) >= self.sequence_length:
                seq = features[-self.sequence_length:]
            else:
                padding = np.zeros(
                    (self.sequence_length - len(features), features.shape[1])
                )
                seq = np.vstack([padding, features])

            seq_tensor = torch.FloatTensor(seq).unsqueeze(0).to(self.device)

            with torch.no_grad():
                pred = self.model(seq_tensor)
                predictions.append(pred.cpu().item())

        predictions = np.array(predictions)
        return np.clip(predictions, 0, None)

    def get_true_rul_last_cycle(self, test_df: pd.DataFrame) -> np.ndarray:
        """Get true RUL at the last cycle of each test engine."""
        last_cycles = test_df.groupby("engine_id").last().reset_index()
        return last_cycles["rul"].values

    def save(self, path: str):
        """Save model weights and config. 保存模型权重和配置"""
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save(
            {
                "model_state_dict": self.model.state_dict(),
                "feature_cols": self.feature_cols,
                "config": {
                    "input_size": len(self.feature_cols),
                    "hidden_size": self.hidden_size,
                    "num_layers": self.num_layers,
                    "dropout": self.dropout,
                    "bidirectional": self.bidirectional,
                },
            },
            path,
        )
        print(f"[LSTM] Model saved to {path}")

    def load(self, path: str):
        """Load model weights. 加载模型权重"""
        checkpoint = torch.load(path, map_location=self.device, weights_only=False)

        self.feature_cols = checkpoint["feature_cols"]
        model_cfg = checkpoint["config"]

        self.model = self._build_model(model_cfg["input_size"])
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model.eval()

        print(f"[LSTM] Model loaded from {path}")
