"""
visualization.py - Interactive Visualization with Plotly
使用Plotly进行交互式可视化

All visualizations are built with Plotly for:
所有可视化均使用Plotly构建，因为：
1. Interactive (zoom, hover, pan) — 交互性（缩放、悬停、平移）
2. Web-native — embeds directly in Streamlit — 原生Web支持
3. Professional appearance — 专业外观
4. Export to static images — 可导出为静态图片
"""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from typing import Dict, List, Optional
import os


# Consistent color palette (统一的颜色方案)
COLORS = {
    "xgboost": "#2196F3",     # Blue
    "lstm": "#FF5722",        # Orange-Red
    "actual": "#4CAF50",      # Green
    "primary": "#1976D2",
    "secondary": "#FF9800",
    "accent": "#9C27B0",
    "background": "#FAFAFA",
}


def plot_rul_distribution(train_df: pd.DataFrame, save_path: Optional[str] = None):
    """
    Plot the distribution of RUL values in training data.
    绘制训练数据中RUL值的分布

    Shows the piece-wise linear degradation pattern:
    展示分段线性退化模式：
    - A spike at max_rul (capped values) → many healthy cycles
    - Uniform-ish distribution below cap → degradation progression
    - 在max_rul处有一个峰值（截断值）→ 许多健康周期
    - 截断值以下分布较均匀 → 退化进程
    """
    fig = go.Figure()

    fig.add_trace(go.Histogram(
        x=train_df["rul"],
        nbinsx=50,
        marker_color=COLORS["primary"],
        opacity=0.8,
        name="RUL Distribution",
    ))

    fig.update_layout(
        title="Distribution of Remaining Useful Life (RUL)",
        xaxis_title="RUL (cycles)",
        yaxis_title="Count",
        template="plotly_white",
        showlegend=False,
    )

    if save_path:
        fig.write_html(save_path)
    return fig


def plot_sensor_degradation(
    train_df: pd.DataFrame,
    engine_ids: List[int] = [1, 5, 10],
    sensors: List[str] = ["s2", "s3", "s4", "s7"],
    save_path: Optional[str] = None,
):
    """
    Plot sensor readings over time for selected engines.
    绘制选定发动机随时间变化的传感器读数

    Purpose: Visualize how sensors change as engines degrade.
    目的：可视化发动机退化过程中传感器的变化

    Healthy → steady sensor values (健康 → 稳定的传感器值)
    Degrading → drifting/volatile sensor values (退化 → 漂移/波动的传感器值)
    """
    n_sensors = len(sensors)
    fig = make_subplots(
        rows=n_sensors,
        cols=1,
        subplot_titles=[f"Sensor {s}" for s in sensors],
        shared_xaxes=True,
        vertical_spacing=0.06,
    )

    colors = px.colors.qualitative.Set2

    for i, sensor in enumerate(sensors, 1):
        for j, eid in enumerate(engine_ids):
            engine_data = train_df[train_df["engine_id"] == eid]
            fig.add_trace(
                go.Scatter(
                    x=engine_data["cycle"],
                    y=engine_data[sensor],
                    mode="lines",
                    name=f"Engine {eid}",
                    line=dict(color=colors[j % len(colors)], width=1),
                    showlegend=(i == 1),  # Show legend only once
                    opacity=0.7,
                ),
                row=i,
                col=1,
            )

    fig.update_layout(
        title="Sensor Degradation Patterns Across Engine Lifecycles",
        height=200 * n_sensors + 100,
        template="plotly_white",
        legend=dict(orientation="h", yanchor="bottom", y=1.02),
    )
    fig.update_xaxes(title_text="Cycle", row=n_sensors, col=1)

    if save_path:
        fig.write_html(save_path)
    return fig


def plot_training_history(
    history: Dict[str, list],
    model_name: str = "Model",
    save_path: Optional[str] = None,
):
    """
    Plot training and validation loss curves.
    绘制训练和验证损失曲线

    Key things to look for (需要关注的要点):
    - Convergence: Both curves should decrease (收敛：两条曲线都应下降)
    - Overfitting: Train loss ↓ but val loss ↑ (过拟合：训练损失↓但验证损失↑)
    - Underfitting: Both losses remain high (欠拟合：两条损失都居高不下)
    """
    fig = go.Figure()

    metric_key = "rmse" if "train_rmse" in history else "loss"
    epochs = list(range(1, len(history[f"train_{metric_key}"]) + 1))

    fig.add_trace(go.Scatter(
        x=epochs,
        y=history[f"train_{metric_key}"],
        mode="lines",
        name=f"Train {metric_key.upper()}",
        line=dict(color=COLORS["primary"], width=2),
    ))

    fig.add_trace(go.Scatter(
        x=epochs,
        y=history[f"val_{metric_key}"],
        mode="lines",
        name=f"Validation {metric_key.upper()}",
        line=dict(color=COLORS["secondary"], width=2, dash="dash"),
    ))

    fig.update_layout(
        title=f"{model_name} Training History",
        xaxis_title="Epoch" if "loss" in history.get("train_loss", [""]) else "Iteration",
        yaxis_title=metric_key.upper(),
        template="plotly_white",
        hovermode="x unified",
    )

    if save_path:
        fig.write_html(save_path)
    return fig


def plot_predictions_vs_actual(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    model_name: str = "Model",
    save_path: Optional[str] = None,
):
    """
    Scatter plot: Predicted RUL vs True RUL.
    散点图：预测RUL vs 真实RUL

    The diagonal line represents perfect predictions.
    对角线代表完美预测。
    Points above → over-prediction (overestimate remaining life → may miss failure)
    Points below → under-prediction (underestimate remaining life → too cautious)
    对角线上方 → 过度预测（高估剩余寿命 → 可能错过故障）
    对角线下方 → 不足预测（低估剩余寿命 → 过于保守）
    """
    fig = go.Figure()

    # Scatter points
    fig.add_trace(go.Scatter(
        x=y_true,
        y=y_pred,
        mode="markers",
        name="Predictions",
        marker=dict(
            color=COLORS["primary"],
            size=8,
            opacity=0.6,
        ),
        text=[f"True: {t:.0f}, Pred: {p:.0f}" for t, p in zip(y_true, y_pred)],
        hoverinfo="text",
    ))

    # Perfect prediction line (完美预测线)
    max_val = max(y_true.max(), y_pred.max())
    fig.add_trace(go.Scatter(
        x=[0, max_val],
        y=[0, max_val],
        mode="lines",
        name="Perfect Prediction",
        line=dict(color="red", width=2, dash="dash"),
    ))

    fig.update_layout(
        title=f"{model_name}: Predicted vs Actual RUL",
        xaxis_title="True RUL (cycles)",
        yaxis_title="Predicted RUL (cycles)",
        template="plotly_white",
        width=600,
        height=600,
    )

    if save_path:
        fig.write_html(save_path)
    return fig


def plot_prediction_error_distribution(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    model_name: str = "Model",
    save_path: Optional[str] = None,
):
    """
    Plot the distribution of prediction errors (residuals).
    绘制预测误差（残差）分布

    A good model should have errors centered around 0.
    好的模型误差应该集中在0附近。
    - Negative errors: predicted too low (under-prediction, 预测过低)
    - Positive errors: predicted too high (over-prediction, 预测过高)
    """
    errors = y_pred - y_true

    fig = go.Figure()

    fig.add_trace(go.Histogram(
        x=errors,
        nbinsx=40,
        marker_color=COLORS["primary"],
        opacity=0.8,
        name="Error Distribution",
    ))

    # Add vertical line at 0
    fig.add_vline(
        x=0,
        line_dash="dash",
        line_color="red",
        annotation_text="Zero Error",
    )

    fig.update_layout(
        title=f"{model_name}: Prediction Error Distribution",
        xaxis_title="Error (Predicted - Actual) [cycles]",
        yaxis_title="Count",
        template="plotly_white",
    )

    if save_path:
        fig.write_html(save_path)
    return fig


def plot_model_comparison(
    results: Dict[str, Dict[str, float]],
    save_path: Optional[str] = None,
):
    """
    Bar chart comparing models across all metrics.
    柱状图对比所有指标上的模型表现

    Uses dual y-axis: left for RMSE/MAE, right for NASA Score.
    使用双Y轴：左轴为RMSE/MAE，右轴为NASA评分
    """
    model_names = list(results.keys())
    metrics = ["RMSE", "MAE", "R2"]

    fig = make_subplots(
        rows=1,
        cols=len(metrics) + 1,
        subplot_titles=metrics + ["NASA Score"],
        horizontal_spacing=0.08,
    )

    colors = [COLORS["xgboost"], COLORS["lstm"]]

    for i, metric in enumerate(metrics, 1):
        for j, name in enumerate(model_names):
            fig.add_trace(
                go.Bar(
                    x=[name],
                    y=[results[name][metric]],
                    name=name if i == 1 else None,
                    marker_color=colors[j % len(colors)],
                    showlegend=(i == 1),
                ),
                row=1,
                col=i,
            )

    # NASA Score (separate due to different scale)
    for j, name in enumerate(model_names):
        fig.add_trace(
            go.Bar(
                x=[name],
                y=[results[name]["NASA_Score"]],
                marker_color=colors[j % len(colors)],
                showlegend=False,
            ),
            row=1,
            col=len(metrics) + 1,
        )

    fig.update_layout(
        title="Model Performance Comparison",
        template="plotly_white",
        height=400,
        barmode="group",
    )

    if save_path:
        fig.write_html(save_path)
    return fig


def plot_engine_prediction_timeline(
    test_df: pd.DataFrame,
    predictions: np.ndarray,
    engine_id: int,
    model_name: str = "Model",
    save_path: Optional[str] = None,
):
    """
    Plot actual vs predicted RUL over time for a single engine.
    绘制单台发动机随时间变化的实际vs预测RUL

    This is one of the most intuitive visualizations for stakeholders:
    这是对利益相关者最直观的可视化之一：
    "As the engine operates, here's what the model predicted vs what happened."
    """
    engine_data = test_df[test_df["engine_id"] == engine_id].copy()
    engine_data = engine_data.sort_values("cycle").reset_index(drop=True)

    # Get predictions for this engine
    engine_mask = test_df["engine_id"] == engine_id
    engine_preds = predictions[test_df.index[engine_mask]]

    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=engine_data["cycle"],
        y=engine_data["rul"],
        mode="lines",
        name="True RUL",
        line=dict(color=COLORS["actual"], width=2),
    ))

    fig.add_trace(go.Scatter(
        x=engine_data["cycle"],
        y=engine_preds,
        mode="lines",
        name=f"{model_name} Predicted RUL",
        line=dict(color=COLORS["primary"], width=2, dash="dot"),
    ))

    fig.update_layout(
        title=f"Engine {engine_id}: RUL Prediction Timeline ({model_name})",
        xaxis_title="Cycle",
        yaxis_title="Remaining Useful Life (cycles)",
        template="plotly_white",
        hovermode="x unified",
    )

    if save_path:
        fig.write_html(save_path)
    return fig


def plot_feature_importance(
    importance_df: pd.DataFrame,
    top_n: int = 20,
    save_path: Optional[str] = None,
):
    """
    Horizontal bar chart of top feature importances.
    前N个特征重要性的水平柱状图

    Feature importance tells us which sensors/features contribute most
    to predicting degradation. This is crucial for:
    特征重要性告诉我们哪些传感器/特征对预测退化贡献最大。这对以下方面至关重要：
    1. Domain experts: Validates which sensors to monitor (验证应监控哪些传感器)
    2. Engineering: Sensor placement optimization (传感器布置优化)
    3. Model debugging: Ensures model uses meaningful features (确保模型使用有意义的特征)
    """
    top_features = importance_df.head(top_n).iloc[::-1]  # Reverse for horizontal bar

    fig = go.Figure()

    fig.add_trace(go.Bar(
        x=top_features["importance"],
        y=top_features["feature"],
        orientation="h",
        marker_color=COLORS["primary"],
    ))

    fig.update_layout(
        title=f"Top {top_n} Feature Importances (XGBoost)",
        xaxis_title="Importance Score",
        yaxis_title="Feature",
        template="plotly_white",
        height=max(400, top_n * 25),
    )

    if save_path:
        fig.write_html(save_path)
    return fig


def save_all_figures(figures: Dict[str, go.Figure], output_dir: str):
    """
    Save all figures to HTML files.
    将所有图表保存为HTML文件

    Args:
        figures: Dict of {name: plotly_figure}
        output_dir: Directory to save files
    """
    os.makedirs(output_dir, exist_ok=True)

    for name, fig in figures.items():
        path = os.path.join(output_dir, f"{name}.html")
        fig.write_html(path)
        print(f"  Saved: {path}")
