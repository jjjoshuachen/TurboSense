"""
evaluation.py - Model Evaluation Metrics for RUL Prediction
RUL预测的模型评估指标

Metrics Overview (指标概览):

1. RMSE (Root Mean Squared Error / 均方根误差):
   - Standard regression metric
   - Penalizes large errors more than small ones (对大误差惩罚更大)
   - Unit: same as RUL (cycles) (单位：与RUL相同，即周期)

2. MAE (Mean Absolute Error / 平均绝对误差):
   - More robust to outliers than RMSE (比RMSE对异常值更鲁棒)
   - Easier to interpret: "on average, predictions are off by X cycles"
   - 更容易理解："平均而言，预测偏差X个周期"

3. R² Score (决定系数):
   - Proportion of variance explained by the model (模型解释的方差比例)
   - R² = 1: perfect predictions | R² = 0: no better than mean | R² < 0: worse than mean

4. NASA Scoring Function (NASA评分函数):
   - ASYMMETRIC: Late predictions (RUL too low) penalized MORE than early ones
   - 非对称：预测偏晚（RUL过低）的惩罚比预测偏早（RUL过高）更重
   - Why? In industry, failing to predict a failure (late) is MORE DANGEROUS
     than a false alarm (early). 漏报比误报更危险。
   - Formula: s = Σ exp(-d/a1) - 1 if d < 0 (early)
              s = Σ exp(d/a2) - 1  if d >= 0 (late)
     where d = predicted_RUL - true_RUL

Interview Talking Point (面试话术):
"We evaluate models using both standard metrics (RMSE, MAE, R²) and the
 NASA asymmetric scoring function. The asymmetric score reflects real-world
 consequences: in predictive maintenance, underestimating RUL (missing a
 failure) has catastrophic consequences compared to overestimating (early
 maintenance is just a cost increase, not a safety risk)."
"""

import numpy as np
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from typing import Dict


def compute_rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute Root Mean Squared Error. 计算均方根误差"""
    return np.sqrt(mean_squared_error(y_true, y_pred))


def compute_mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute Mean Absolute Error. 计算平均绝对误差"""
    return mean_absolute_error(y_true, y_pred)


def compute_r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute R² Score. 计算决定系数"""
    return r2_score(y_true, y_pred)


def compute_nasa_score(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    a1: int = 13,
    a2: int = 10,
) -> float:
    """
    Compute NASA's asymmetric scoring function for RUL prediction.
    计算NASA的非对称RUL预测评分函数

    The scoring function penalizes late predictions (under-prediction of RUL)
    more heavily than early predictions (over-prediction of RUL).
    该评分函数对预测偏晚（低估RUL）的惩罚比预测偏早（高估RUL）更重

    Mathematical formulation (数学公式):
    d = predicted - actual
    
    If d < 0 (predicted RUL > actual RUL, i.e., EARLY / 偏早):
        score += exp(-d / a1) - 1
    If d >= 0 (predicted RUL <= actual RUL, i.e., LATE / 偏晚):
        score += exp(d / a2) - 1

    Lower score is better. 越低越好。

    Args:
        y_true: True RUL values
        y_pred: Predicted RUL values
        a1: Penalty coefficient for early predictions (default: 13)
        a2: Penalty coefficient for late predictions (default: 10)

    Returns:
        NASA score (lower is better)
    """
    d = y_pred - y_true  # Positive d means predicted more remaining life than actual

    # Vectorized computation (向量化计算)
    scores = np.where(
        d < 0,
        np.exp(-d / a1) - 1,  # Early prediction penalty (偏早惩罚)
        np.exp(d / a2) - 1,   # Late prediction penalty (偏晚惩罚，更严重)
    )

    return float(np.sum(scores))


def evaluate_model(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    model_name: str = "Model",
    config: dict = None,
) -> Dict[str, float]:
    """
    Comprehensive model evaluation.
    综合模型评估

    Args:
        y_true: True RUL values
        y_pred: Predicted RUL values
        model_name: Name for display
        config: Configuration (for NASA score parameters)

    Returns:
        Dictionary of metric name → value
    """
    # Get NASA score parameters from config
    eval_cfg = config.get("evaluation", {}) if config else {}
    a1 = eval_cfg.get("score_a1", 13)
    a2 = eval_cfg.get("score_a2", 10)

    metrics = {
        "RMSE": compute_rmse(y_true, y_pred),
        "MAE": compute_mae(y_true, y_pred),
        "R2": compute_r2(y_true, y_pred),
        "NASA_Score": compute_nasa_score(y_true, y_pred, a1, a2),
    }

    # Print results
    print(f"\n{'='*50}")
    print(f"  {model_name} Evaluation Results")
    print(f"{'='*50}")
    print(f"  RMSE:        {metrics['RMSE']:.4f} cycles")
    print(f"  MAE:         {metrics['MAE']:.4f} cycles")
    print(f"  R² Score:    {metrics['R2']:.4f}")
    print(f"  NASA Score:  {metrics['NASA_Score']:.2f} (lower is better)")
    print(f"{'='*50}")

    return metrics


def compare_models(
    results: Dict[str, Dict[str, float]],
) -> str:
    """
    Generate a comparison summary between models.
    生成模型间的对比摘要

    Args:
        results: Dict of {model_name: {metric_name: value}}

    Returns:
        Formatted comparison string
    """
    lines = ["\n" + "=" * 60]
    lines.append("  MODEL COMPARISON SUMMARY")
    lines.append("=" * 60)

    # Header
    model_names = list(results.keys())
    header = f"  {'Metric':<15}"
    for name in model_names:
        header += f" {name:>12}"
    header += f" {'Winner':>12}"
    lines.append(header)
    lines.append("-" * 60)

    # Each metric
    for metric in ["RMSE", "MAE", "R2", "NASA_Score"]:
        row = f"  {metric:<15}"
        values = {}

        for name in model_names:
            val = results[name][metric]
            values[name] = val
            row += f" {val:>12.4f}"

        # Determine winner (确定胜者)
        if metric == "R2":
            winner = max(values, key=values.get)  # Higher is better
        else:
            winner = min(values, key=values.get)  # Lower is better

        row += f" {winner + ' ✓':>12}"
        lines.append(row)

    lines.append("=" * 60)

    comparison_text = "\n".join(lines)
    print(comparison_text)
    return comparison_text
