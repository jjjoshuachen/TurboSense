"""
data_loader.py - NASA C-MAPSS Dataset Loader & Preprocessor
NASA C-MAPSS 涡轮发动机数据集加载与预处理模块

Dataset Description (数据集说明):
- C-MAPSS = Commercial Modular Aero-Propulsion System Simulation
- Each row: [engine_id, cycle, op_setting1-3, sensor1-21]
- Training data: Complete run-to-failure trajectories (完整的从运行到故障的轨迹)
- Test data: Partial trajectories (需要预测的部分轨迹)
- RUL labels: True remaining cycles for test data last cycle (测试集最后一个周期的真实剩余寿命)

Key Concept - RUL (Remaining Useful Life / 剩余使用寿命):
  RUL = max_cycle_of_engine - current_cycle
  Capped at max_rul (e.g., 125) because early degradation is undetectable
  截断处理：发动机早期运行时退化不可观测，因此将过大的RUL值截断
"""

import os
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from typing import Tuple, Dict, Optional
import yaml


# Column names for C-MAPSS dataset
# C-MAPSS数据集的列名定义
COLUMN_NAMES = (
    ["engine_id", "cycle"]
    + [f"op_setting{i}" for i in range(1, 4)]     # 3 operational settings (操作设置)
    + [f"s{i}" for i in range(1, 22)]              # 21 sensor readings (传感器读数)
)


def load_config(config_path: str = "config/config.yaml") -> dict:
    """Load configuration from YAML file. 从YAML文件加载配置"""
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def load_raw_data(
    data_dir: str, dataset: str = "FD001"
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    """
    Load raw C-MAPSS data files.
    加载原始C-MAPSS数据文件

    The raw .txt files are space-delimited with no headers.
    原始txt文件是空格分隔、无表头的

    Args:
        data_dir: Directory containing the .txt files
        dataset: Which subset to load (FD001-FD004)

    Returns:
        train_df: Training data with run-to-failure sequences
        test_df: Test data with partial sequences
        rul_df: True RUL values for the last cycle of each test engine
    """
    # --- Load training data ---
    # Each engine runs until failure; last cycle = failure point
    # 每台发动机运行直到故障，最后一个周期即为故障点
    train_path = os.path.join(data_dir, f"train_{dataset}.txt")
    train_df = pd.read_csv(
        train_path, sep=r"\s+", header=None, names=COLUMN_NAMES
    )

    # --- Load test data ---
    # Each engine's sequence is cut short; we predict RUL at the cut point
    # 每台发动机的序列被截断，我们需要预测截断点的RUL
    test_path = os.path.join(data_dir, f"test_{dataset}.txt")
    test_df = pd.read_csv(
        test_path, sep=r"\s+", header=None, names=COLUMN_NAMES
    )

    # --- Load RUL labels ---
    # One value per test engine: the true RUL at the last observed cycle
    # 每台测试发动机一个值：最后观测周期的真实RUL
    rul_path = os.path.join(data_dir, f"RUL_{dataset}.txt")
    rul_df = pd.read_csv(rul_path, sep=r"\s+", header=None, names=["rul"])

    print(f"[DataLoader] Loaded {dataset}:")
    print(f"  Train: {train_df.shape[0]} rows, {train_df['engine_id'].nunique()} engines")
    print(f"  Test:  {test_df.shape[0]} rows, {test_df['engine_id'].nunique()} engines")

    return train_df, test_df, rul_df["rul"]


def compute_rul(df: pd.DataFrame, max_rul: int = 125) -> pd.DataFrame:
    """
    Compute Remaining Useful Life for training data.
    计算训练数据的剩余使用寿命

    Strategy: Piece-wise linear degradation model (分段线性退化模型)
    - For each engine, RUL at cycle t = max_cycle - t
    - Cap RUL at max_rul (early cycles show no measurable degradation)
    
    Why cap? (为什么要截断?)
    In reality, a brand new engine and one at cycle 50 are both "healthy".
    We can't distinguish RUL=200 from RUL=300 using sensor data alone.
    实际上，全新发动机和运行50个周期的发动机传感器读数几乎相同，
    我们无法仅通过传感器数据区分RUL=200和RUL=300

    Args:
        df: Training dataframe with engine_id and cycle columns
        max_rul: Maximum RUL cap value

    Returns:
        DataFrame with added 'rul' column
    """
    df = df.copy()

    # Get maximum cycle (= failure point) for each engine
    # 获取每台发动机的最大周期（即故障点）
    max_cycles = df.groupby("engine_id")["cycle"].max().reset_index()
    max_cycles.columns = ["engine_id", "max_cycle"]

    # Merge and compute RUL
    df = df.merge(max_cycles, on="engine_id", how="left")
    df["rul"] = df["max_cycle"] - df["cycle"]

    # Apply piece-wise linear cap
    # 应用分段线性截断：min(实际RUL, 最大RUL)
    df["rul"] = df["rul"].clip(upper=max_rul)

    df.drop("max_cycle", axis=1, inplace=True)
    return df


def compute_test_rul(test_df: pd.DataFrame, rul_labels: pd.Series) -> pd.DataFrame:
    """
    Attach true RUL labels to test data.
    将真实RUL标签附加到测试数据

    For test data, RUL is computed relative to the last observed cycle + true RUL.
    测试数据的RUL = (最大观测周期 + 真实RUL标签) - 当前周期

    Args:
        test_df: Test dataframe
        rul_labels: True RUL at the last cycle of each test engine

    Returns:
        Test dataframe with 'rul' column
    """
    df = test_df.copy()

    # Map true RUL to each engine
    # engine_id is 1-indexed, rul_labels is 0-indexed
    max_cycles = df.groupby("engine_id")["cycle"].max().reset_index()
    max_cycles.columns = ["engine_id", "max_cycle"]
    max_cycles["true_rul_at_end"] = rul_labels.values

    df = df.merge(max_cycles, on="engine_id", how="left")

    # RUL at any cycle = (max_observed_cycle + true_rul_at_end) - current_cycle
    # 任意周期的RUL = (最大观测周期 + 最后周期真实RUL) - 当前周期
    df["rul"] = (df["max_cycle"] + df["true_rul_at_end"]) - df["cycle"]
    df.drop(["max_cycle", "true_rul_at_end"], axis=1, inplace=True)

    return df


def normalize_by_condition(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    sensor_cols: list,
    op_cols: list,
) -> Tuple[pd.DataFrame, pd.DataFrame, StandardScaler]:
    """
    Normalize sensor readings using StandardScaler.
    使用标准化（Z-score）对传感器数据进行归一化

    Why StandardScaler? (为什么用标准化而不是归一化?)
    - Sensor readings have different scales (e.g., temperature vs pressure)
    - StandardScaler preserves the relative distribution shape
    - More robust to outliers than MinMaxScaler
    传感器读数量纲不同（温度vs压力），标准化保持分布形状，对异常值更鲁棒

    Args:
        train_df: Training data
        test_df: Test data
        sensor_cols: Sensor column names to normalize
        op_cols: Operational setting column names to normalize

    Returns:
        Normalized train_df, test_df, and fitted scaler
    """
    cols_to_normalize = sensor_cols + op_cols
    scaler = StandardScaler()

    # Fit on training data ONLY (防止数据泄露：只在训练集上拟合)
    # CRITICAL: Never fit on test data — this would cause data leakage
    train_df = train_df.copy()
    test_df = test_df.copy()

    train_df[cols_to_normalize] = scaler.fit_transform(train_df[cols_to_normalize])
    test_df[cols_to_normalize] = scaler.transform(test_df[cols_to_normalize])

    return train_df, test_df, scaler


def preprocess_pipeline(
    config: dict,
) -> Tuple[pd.DataFrame, pd.DataFrame, StandardScaler]:
    """
    Complete data preprocessing pipeline.
    完整的数据预处理流水线

    Pipeline steps (流水线步骤):
    1. Load raw data (加载原始数据)
    2. Compute RUL labels (计算RUL标签)
    3. Drop constant/useless sensors (丢弃常量/无用传感器)
    4. Normalize sensor readings (归一化传感器读数)

    Args:
        config: Configuration dictionary

    Returns:
        Preprocessed train_df, test_df, and scaler
    """
    data_cfg = config["data"]
    feat_cfg = config["features"]

    # Step 1: Load raw data
    train_df, test_df, rul_labels = load_raw_data(
        data_cfg["raw_dir"], data_cfg["dataset"]
    )

    # Step 2: Compute RUL
    train_df = compute_rul(train_df, data_cfg["max_rul"])
    test_df = compute_test_rul(test_df, rul_labels)

    # Step 3: Identify sensor columns and drop useless ones
    # 识别传感器列并丢弃无用列（方差接近0的传感器）
    all_sensor_cols = [f"s{i}" for i in range(1, 22)]
    drop_sensors = feat_cfg.get("drop_sensors", [])
    sensor_cols = [s for s in all_sensor_cols if s not in drop_sensors]

    cols_to_drop = [s for s in drop_sensors if s in train_df.columns]
    train_df.drop(cols_to_drop, axis=1, inplace=True)
    test_df.drop(cols_to_drop, axis=1, inplace=True)

    print(f"[Preprocess] Dropped {len(cols_to_drop)} constant sensors: {cols_to_drop}")
    print(f"[Preprocess] Remaining sensors: {len(sensor_cols)}")

    # Step 4: Normalize
    op_cols = feat_cfg["op_settings"]
    train_df, test_df, scaler = normalize_by_condition(
        train_df, test_df, sensor_cols, op_cols
    )

    print(f"[Preprocess] Final train shape: {train_df.shape}")
    print(f"[Preprocess] Final test shape:  {test_df.shape}")

    return train_df, test_df, scaler


# ============================================================
# Quick test (快速测试)
# ============================================================
if __name__ == "__main__":
    config = load_config()
    train_df, test_df, scaler = preprocess_pipeline(config)
    print("\nTrain data sample:")
    print(train_df.head())
    print(f"\nRUL distribution: mean={train_df['rul'].mean():.1f}, "
          f"std={train_df['rul'].std():.1f}")
