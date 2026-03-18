"""
xgboost_model.py - XGBoost Model for RUL Prediction
XGBoost梯度提升树模型用于RUL预测

Why XGBoost for RUL? (为什么用XGBoost做RUL预测?)
1. Handles tabular features naturally (天然适合表格特征)
2. Built-in feature importance → interpretability (内置特征重要性 → 可解释性)
3. Robust to noise and missing values (对噪声和缺失值鲁棒)
4. Fast training and inference (训练和推理速度快)
5. Strong baseline — often hard to beat with deep learning on small datasets
   (强基线 — 在小数据集上深度学习往往难以超越)

XGBoost vs LSTM Trade-offs (权衡):
- XGBoost: Uses flattened features at each time step (每个时间步的扁平特征)
  → Cannot naturally model sequential dependencies
  → But rolling/EMA features capture some temporal info
- LSTM: Uses raw sequences (原始序列)
  → Naturally models temporal dependencies
  → Requires more data and careful tuning

Interview Talking Point (面试话术):
"We use XGBoost as a strong baseline because it excels on structured tabular data.
 The feature engineering pipeline (rolling stats, EMA, trends) compensates for
 XGBoost's inability to model sequences directly. In our experiments, XGBoost
 achieves competitive RMSE, validating the quality of our feature engineering."
"""

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.model_selection import train_test_split
from typing import Dict, Tuple, Optional, List
import json
import os


class XGBoostRULPredictor:
    """
    XGBoost-based RUL predictor with training, prediction, and analysis capabilities.
    基于XGBoost的RUL预测器，包含训练、预测和分析功能
    """

    def __init__(self, config: dict):
        """
        Initialize XGBoost predictor.

        Args:
            config: Full configuration dictionary
        """
        self.config = config
        xgb_cfg = config["xgboost"]

        # Initialize XGBoost regressor with tuned hyperparameters
        # 使用调优后的超参数初始化XGBoost回归器
        self.model = xgb.XGBRegressor(
            **xgb_cfg["params"],
            objective="reg:squarederror",  # MSE loss for regression (回归用MSE损失)
            tree_method="hist",  # Fast histogram-based method (快速直方图方法)
            device="cuda",  # Use GPU if available, falls back to CPU
        )
        self.early_stopping_rounds = xgb_cfg.get("early_stopping_rounds", 20)
        self.feature_cols: Optional[List[str]] = None
        self.feature_importance_: Optional[pd.DataFrame] = None

    def train(
        self,
        train_df: pd.DataFrame,
        feature_cols: List[str],
        val_split: float = 0.2,
    ) -> Dict[str, list]:
        """
        Train XGBoost model with early stopping.
        使用早停法训练XGBoost模型

        Early Stopping Strategy (早停策略):
        - Split training data into train/validation
        - Monitor validation RMSE each round
        - Stop if no improvement for N rounds → prevents overfitting
        - 将训练数据分为训练/验证集，每轮监控验证RMSE，N轮无改善则停止 → 防止过拟合

        Args:
            train_df: Training dataframe with features and 'rul' column
            feature_cols: List of feature column names
            val_split: Validation split ratio

        Returns:
            Training history dictionary with losses
        """
        self.feature_cols = feature_cols

        X = train_df[feature_cols].values
        y = train_df["rul"].values

        # Stratified-ish split: split by engine to avoid data leakage
        # 按发动机分组切分，避免同一发动机的数据同时出现在训练和验证集
        # This is CRITICAL — random row splitting would leak temporal info
        # 这很关键 — 随机行切分会泄露时间信息
        engine_ids = train_df["engine_id"].unique()
        n_val = max(1, int(len(engine_ids) * val_split))
        np.random.seed(42)
        val_engines = np.random.choice(engine_ids, size=n_val, replace=False)

        train_mask = ~train_df["engine_id"].isin(val_engines)
        val_mask = train_df["engine_id"].isin(val_engines)

        X_train, X_val = X[train_mask], X[val_mask]
        y_train, y_val = y[train_mask], y[val_mask]

        print(f"[XGBoost] Training on {X_train.shape[0]} samples, "
              f"validating on {X_val.shape[0]} samples")
        print(f"[XGBoost] Features: {len(feature_cols)}")

        # Train with early stopping on validation set
        # 使用验证集进行早停训练
        self.model.fit(
            X_train,
            y_train,
            eval_set=[(X_train, y_train), (X_val, y_val)],
            verbose=20,  # Print every 20 rounds
        )

        # Extract training history
        results = self.model.evals_result()
        history = {
            "train_rmse": results["validation_0"]["rmse"],
            "val_rmse": results["validation_1"]["rmse"],
        }

        # Compute feature importance
        # 计算特征重要性
        self._compute_feature_importance()

        best_round = self.model.best_iteration
        print(f"\n[XGBoost] Best iteration: {best_round}")
        print(f"[XGBoost] Best val RMSE: {min(history['val_rmse']):.4f}")

        return history

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        """
        Predict RUL for given data.
        预测给定数据的RUL

        Args:
            df: Dataframe with feature columns

        Returns:
            Array of predicted RUL values
        """
        X = df[self.feature_cols].values
        predictions = self.model.predict(X)

        # Clip predictions to non-negative values (RUL cannot be negative)
        # 将预测值裁剪为非负值（RUL不可能为负）
        predictions = np.clip(predictions, 0, None)

        return predictions

    def predict_last_cycle(self, test_df: pd.DataFrame) -> np.ndarray:
        """
        Predict RUL only at the last observed cycle of each engine.
        仅预测每台发动机最后观测周期的RUL

        This is the standard evaluation protocol for C-MAPSS:
        Only the prediction at the last cycle matters.
        这是C-MAPSS的标准评估协议：只有最后一个周期的预测才重要

        Args:
            test_df: Test dataframe

        Returns:
            Array of RUL predictions (one per engine)
        """
        # Get last cycle for each engine
        last_cycles = test_df.groupby("engine_id").last().reset_index()
        return self.predict(last_cycles)

    def get_true_rul_last_cycle(self, test_df: pd.DataFrame) -> np.ndarray:
        """Get true RUL at the last cycle of each test engine.
        获取每台测试发动机最后周期的真实RUL"""
        last_cycles = test_df.groupby("engine_id").last().reset_index()
        return last_cycles["rul"].values

    def _compute_feature_importance(self):
        """
        Compute and store feature importance rankings.
        计算并存储特征重要性排名

        Uses 'gain' importance: average gain of splits using this feature.
        使用"增益"重要性：使用该特征的分裂的平均增益
        Gain importance is more reliable than 'weight' (split count).
        增益重要性比"权重"（分裂次数）更可靠
        """
        importance_scores = self.model.feature_importances_
        self.feature_importance_ = pd.DataFrame({
            "feature": self.feature_cols,
            "importance": importance_scores,
        }).sort_values("importance", ascending=False).reset_index(drop=True)

    def get_top_features(self, n: int = 20) -> pd.DataFrame:
        """Get top N most important features. 获取前N个最重要的特征"""
        if self.feature_importance_ is None:
            raise ValueError("Model not trained yet. Call train() first.")
        return self.feature_importance_.head(n)

    def save(self, path: str):
        """Save model to file. 保存模型到文件"""
        os.makedirs(os.path.dirname(path), exist_ok=True)
        self.model.save_model(path)

        # Also save feature columns
        meta_path = path.replace(".json", "_meta.json")
        with open(meta_path, "w") as f:
            json.dump({"feature_cols": self.feature_cols}, f)

        print(f"[XGBoost] Model saved to {path}")

    def load(self, path: str):
        """Load model from file. 从文件加载模型"""
        self.model.load_model(path)

        meta_path = path.replace(".json", "_meta.json")
        if os.path.exists(meta_path):
            with open(meta_path, "r") as f:
                meta = json.load(f)
                self.feature_cols = meta["feature_cols"]

        print(f"[XGBoost] Model loaded from {path}")
