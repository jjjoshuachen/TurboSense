"""
feature_engineering.py - Feature Engineering Pipeline for RUL Prediction
RUL预测的特征工程流水线

Key Insight (核心思想):
  Raw sensor readings are noisy and high-dimensional.
  Feature engineering extracts meaningful degradation signals by:
  1. Rolling statistics — capture local trends (滚动统计 — 捕获局部趋势)
  2. Exponential moving averages — weight recent data more (指数移动平均 — 近期数据权重更高)
  3. Sensor trend slopes — linear degradation rate (传感器趋势斜率 — 线性退化速率)
  4. Health indicators — composite degradation scores (健康指标 — 综合退化评分)

Why this matters for interviews (面试要点):
  "Feature engineering is the bridge between domain knowledge and ML models.
   For predictive maintenance, we exploit temporal patterns in sensor data —
   rolling windows capture short-term degradation, while trend slopes capture
   the overall trajectory toward failure."
"""

import numpy as np
import pandas as pd
from typing import List, Tuple
from tqdm import tqdm


def get_sensor_columns(df: pd.DataFrame) -> List[str]:
    """Get list of sensor columns present in the dataframe.
    获取数据框中存在的传感器列"""
    return [col for col in df.columns if col.startswith("s") and col[1:].isdigit()]


def add_rolling_features(
    df: pd.DataFrame,
    sensor_cols: List[str],
    window_sizes: List[int] = [5, 10, 20],
) -> pd.DataFrame:
    """
    Add rolling window statistical features for each sensor.
    为每个传感器添加滚动窗口统计特征

    Rolling statistics capture LOCAL temporal patterns:
    滚动统计捕获局部时间模式：
    - Mean: smoothed sensor value (平滑后的传感器值)
    - Std: local variability / noise level (局部变异性/噪声水平)
    - Min/Max: local extremes (局部极值)

    Technical Detail (技术细节):
    We use min_periods=1 so that the first few cycles (where window
    isn't full yet) still produce values instead of NaN.
    使用min_periods=1确保序列开头也能产生值而非NaN

    Args:
        df: Input dataframe (must be sorted by engine_id, cycle)
        sensor_cols: Sensor columns to compute features for
        window_sizes: List of window sizes

    Returns:
        DataFrame with added rolling features
    """
    df = df.copy()

    for window in window_sizes:
        print(f"  Computing rolling features (window={window})...")
        for col in sensor_cols:
            # Group by engine — rolling must NOT cross engine boundaries
            # 按发动机分组 — 滚动窗口不能跨越不同发动机的边界
            grouped = df.groupby("engine_id")[col]

            df[f"{col}_roll_mean_{window}"] = grouped.transform(
                lambda x: x.rolling(window, min_periods=1).mean()
            )
            df[f"{col}_roll_std_{window}"] = grouped.transform(
                lambda x: x.rolling(window, min_periods=1).std().fillna(0)
            )

    return df


def add_ema_features(
    df: pd.DataFrame,
    sensor_cols: List[str],
    spans: List[int] = [5, 10, 20],
) -> pd.DataFrame:
    """
    Add Exponential Moving Average features.
    添加指数移动平均特征

    EMA vs Simple Moving Average (EMA vs 简单移动平均):
    - EMA assigns exponentially decreasing weights to older observations
    - More responsive to recent changes → better for detecting onset of degradation
    - EMA对旧数据赋予指数衰减权重，对近期变化更敏感 → 更适合检测退化起始

    Formula (公式): EMA_t = α * x_t + (1-α) * EMA_{t-1}, where α = 2/(span+1)

    Args:
        df: Input dataframe
        sensor_cols: Sensor columns
        spans: EMA span values (larger = smoother)

    Returns:
        DataFrame with added EMA features
    """
    df = df.copy()

    for span in spans:
        print(f"  Computing EMA features (span={span})...")
        for col in sensor_cols:
            df[f"{col}_ema_{span}"] = df.groupby("engine_id")[col].transform(
                lambda x: x.ewm(span=span, min_periods=1).mean()
            )

    return df


def add_trend_features(
    df: pd.DataFrame,
    sensor_cols: List[str],
    window: int = 10,
) -> pd.DataFrame:
    """
    Add linear trend (slope) features for each sensor.
    为每个传感器添加线性趋势（斜率）特征

    How it works (工作原理):
    For each window, fit a simple linear regression y = a*x + b
    and extract the slope 'a'. This represents the rate of change.
    对每个窗口拟合简单线性回归，提取斜率表示变化速率

    Positive slope → sensor value increasing (传感器值上升)
    Negative slope → sensor value decreasing (传感器值下降)
    Near-zero slope → stable (稳定)

    A suddenly increasing/decreasing slope signals degradation onset.
    斜率突然增大/减小意味着退化开始

    Args:
        df: Input dataframe
        sensor_cols: Sensor columns
        window: Window size for slope computation

    Returns:
        DataFrame with added trend features
    """
    df = df.copy()

    print(f"  Computing trend features (window={window})...")
    for col in sensor_cols:
        # Difference between current and lagged value (approximates slope)
        # 当前值与滞后值的差分（近似斜率）
        df[f"{col}_diff"] = df.groupby("engine_id")[col].diff().fillna(0)

        # Rolling mean of differences = smoothed slope
        # 差分的滚动均值 = 平滑后的斜率
        df[f"{col}_trend_{window}"] = df.groupby("engine_id")[
            f"{col}_diff"
        ].transform(lambda x: x.rolling(window, min_periods=1).mean())

    # Drop intermediate diff columns
    diff_cols = [f"{col}_diff" for col in sensor_cols]
    df.drop(diff_cols, axis=1, inplace=True)

    return df


def add_health_indicator(
    df: pd.DataFrame, sensor_cols: List[str]
) -> pd.DataFrame:
    """
    Compute a composite Health Indicator (HI) from sensor data.
    从传感器数据计算综合健康指标(HI)

    Concept (概念):
    Instead of monitoring 14+ sensors individually, we create a single
    score that summarizes the overall "health" of the engine.
    与其单独监控14+个传感器，不如创建一个综合评分来总结发动机的整体"健康状况"

    Method: Mean absolute deviation from initial state
    方法：与初始状态的平均绝对偏差
    - Healthy engine → HI ≈ 0
    - Degraded engine → HI >> 0

    Args:
        df: Input dataframe with normalized sensor values
        sensor_cols: Sensor columns

    Returns:
        DataFrame with added 'health_indicator' column
    """
    df = df.copy()

    # Compute mean of absolute sensor values as a proxy for deviation
    # from nominal operating condition
    # 计算传感器绝对值的均值作为偏离标称工况的代理指标
    df["health_indicator"] = df[sensor_cols].abs().mean(axis=1)

    # Cumulative degradation: running mean of health indicator
    # 累积退化：健康指标的累计均值
    df["cumulative_degradation"] = df.groupby("engine_id")[
        "health_indicator"
    ].transform(lambda x: x.expanding().mean())

    return df


def add_cycle_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add cycle-based features.
    添加基于周期的特征

    Rationale (原理):
    - Normalized cycle: How far into its life is this engine? (寿命进度百分比)
    - Cycle squared: Captures non-linear degradation (捕获非线性退化)

    Args:
        df: Input dataframe

    Returns:
        DataFrame with cycle features
    """
    df = df.copy()

    # Normalized cycle within each engine's observed range
    # 在每台发动机观测范围内的归一化周期
    df["cycle_norm"] = df.groupby("engine_id")["cycle"].transform(
        lambda x: (x - x.min()) / (x.max() - x.min() + 1e-8)
    )

    # Quadratic term for non-linear degradation modeling
    # 二次项用于非线性退化建模
    df["cycle_squared"] = df["cycle_norm"] ** 2

    return df


def feature_engineering_pipeline(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    config: dict,
) -> Tuple[pd.DataFrame, pd.DataFrame, List[str]]:
    """
    Complete feature engineering pipeline.
    完整的特征工程流水线

    Pipeline Overview (流水线概览):
    Raw sensors → Rolling stats → EMA → Trends → Health indicator → Cycle features
    原始传感器 → 滚动统计 → 指数移动平均 → 趋势斜率 → 健康指标 → 周期特征

    Args:
        train_df: Preprocessed training data
        test_df: Preprocessed test data
        config: Configuration dictionary

    Returns:
        Feature-enriched train_df, test_df, and list of feature column names
    """
    feat_cfg = config["features"]
    window_sizes = feat_cfg.get("window_sizes", [5, 10, 20])

    sensor_cols = get_sensor_columns(train_df)
    print(f"\n[FeatureEng] Starting feature engineering on {len(sensor_cols)} sensors...")

    # Ensure data is sorted (确保数据已排序)
    train_df = train_df.sort_values(["engine_id", "cycle"]).reset_index(drop=True)
    test_df = test_df.sort_values(["engine_id", "cycle"]).reset_index(drop=True)

    # Step 1: Rolling features (滚动特征)
    print("[FeatureEng] Step 1/5: Rolling statistics...")
    train_df = add_rolling_features(train_df, sensor_cols, window_sizes)
    test_df = add_rolling_features(test_df, sensor_cols, window_sizes)

    # Step 2: EMA features (指数移动平均特征)
    print("[FeatureEng] Step 2/5: Exponential Moving Averages...")
    train_df = add_ema_features(train_df, sensor_cols, spans=[10])
    test_df = add_ema_features(test_df, sensor_cols, spans=[10])

    # Step 3: Trend features (趋势特征)
    print("[FeatureEng] Step 3/5: Trend slopes...")
    train_df = add_trend_features(train_df, sensor_cols, window=10)
    test_df = add_trend_features(test_df, sensor_cols, window=10)

    # Step 4: Health indicator (健康指标)
    print("[FeatureEng] Step 4/5: Health indicator...")
    train_df = add_health_indicator(train_df, sensor_cols)
    test_df = add_health_indicator(test_df, sensor_cols)

    # Step 5: Cycle features (周期特征)
    print("[FeatureEng] Step 5/5: Cycle features...")
    train_df = add_cycle_features(train_df)
    test_df = add_cycle_features(test_df)

    # Identify all feature columns (exclude metadata and target)
    # 确定所有特征列（排除元数据和目标变量）
    non_feature_cols = {"engine_id", "cycle", "rul"}
    feature_cols = [c for c in train_df.columns if c not in non_feature_cols]

    # Fill any remaining NaN with 0
    train_df[feature_cols] = train_df[feature_cols].fillna(0)
    test_df[feature_cols] = test_df[feature_cols].fillna(0)

    print(f"\n[FeatureEng] Complete! Total features: {len(feature_cols)}")
    print(f"[FeatureEng] Train shape: {train_df.shape}")
    print(f"[FeatureEng] Test shape:  {test_df.shape}")

    return train_df, test_df, feature_cols


# ============================================================
# Quick test
# ============================================================
if __name__ == "__main__":
    from data_loader import load_config, preprocess_pipeline

    config = load_config()
    train_df, test_df, scaler = preprocess_pipeline(config)
    train_df, test_df, feature_cols = feature_engineering_pipeline(
        train_df, test_df, config
    )
    print(f"\nFeature columns ({len(feature_cols)}):")
    for i, col in enumerate(feature_cols[:20]):
        print(f"  {i+1}. {col}")
    print("  ...")
