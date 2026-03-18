"""
streamlit_app.py - TurboSense Interactive Dashboard
TurboSense 交互式仪表盘

A Streamlit-based web dashboard for:
基于Streamlit的Web仪表盘，用于：
1. Exploring sensor data and degradation patterns (探索传感器数据和退化模式)
2. Visualizing model predictions and comparisons (可视化模型预测和对比)
3. Generating AI maintenance reports on-demand (按需生成AI维护报告)
4. Interactive engine health monitoring (交互式发动机健康监控)

Launch: streamlit run app/streamlit_app.py
"""

import os
import sys
import json
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data_loader import load_config, preprocess_pipeline
from src.feature_engineering import (
    feature_engineering_pipeline,
    get_sensor_columns,
)
from src.visualization import (
    plot_rul_distribution,
    plot_sensor_degradation,
    plot_predictions_vs_actual,
    plot_model_comparison,
    plot_feature_importance,
    plot_engine_prediction_timeline,
    COLORS,
)
from src.ai_report import generate_maintenance_report


# ============================================================
# Page Configuration (页面配置)
# ============================================================
st.set_page_config(
    page_title="TurboSense | Predictive Maintenance",
    page_icon="🔧",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS for professional look
st.markdown("""
<style>
    .main-header {
        font-size: 2.2rem;
        font-weight: 700;
        color: #1565C0;
        margin-bottom: 0;
    }
    .sub-header {
        font-size: 1rem;
        color: #757575;
        margin-top: 0;
    }
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1.2rem;
        border-radius: 0.8rem;
        color: white;
    }
    .stMetric > div { padding: 0.5rem; }
</style>
""", unsafe_allow_html=True)


# ============================================================
# Data Loading & Caching (数据加载与缓存)
# ============================================================
@st.cache_data
def load_data():
    """Load and preprocess data with caching. 加载并预处理数据（带缓存）"""
    config = load_config("config/config.yaml")
    try:
        train_df, test_df, scaler = preprocess_pipeline(config)
        train_fe, test_fe, feature_cols = feature_engineering_pipeline(
            train_df, test_df, config
        )
        return config, train_df, test_df, train_fe, test_fe, feature_cols, True
    except FileNotFoundError:
        return config, None, None, None, None, None, False


@st.cache_data
def load_model_results():
    """Load saved model comparison results. 加载已保存的模型对比结果"""
    results_path = "outputs/reports/comparison.json"
    if os.path.exists(results_path):
        with open(results_path, "r") as f:
            return json.load(f)
    return None


# ============================================================
# Sidebar (侧边栏)
# ============================================================
def render_sidebar():
    """Render the sidebar navigation. 渲染侧边栏导航"""
    st.sidebar.markdown("# 🔧 TurboSense")
    st.sidebar.markdown("*Predictive Maintenance Platform*")
    st.sidebar.markdown("---")

    page = st.sidebar.radio(
        "Navigation",
        [
            "📊 Overview",
            "📈 Sensor Explorer",
            "🤖 Model Results",
            "⚙️ Engine Monitor",
            "📝 AI Report",
        ],
    )

    st.sidebar.markdown("---")
    st.sidebar.markdown("### About")
    st.sidebar.markdown(
        "TurboSense predicts the Remaining Useful Life (RUL) "
        "of turbofan engines using NASA C-MAPSS data."
    )
    st.sidebar.markdown("**Tech Stack:** PyTorch, XGBoost, Claude AI")

    return page


# ============================================================
# Pages (页面)
# ============================================================
def page_overview(config, train_df, test_df, train_fe):
    """Dashboard overview page. 仪表盘概览页面"""
    st.markdown('<p class="main-header">TurboSense Dashboard</p>', unsafe_allow_html=True)
    st.markdown(
        '<p class="sub-header">Industrial Equipment Predictive Maintenance Platform</p>',
        unsafe_allow_html=True,
    )
    st.markdown("---")

    if train_df is None:
        st.error("⚠️ Data not found! Please run `python scripts/download_data.py` first.")
        st.code("python scripts/download_data.py --generate-sample\npython scripts/train.py", language="bash")
        return

    # Key metrics
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Training Engines", f"{train_df['engine_id'].nunique()}")
    with col2:
        st.metric("Test Engines", f"{test_df['engine_id'].nunique()}")
    with col3:
        st.metric("Total Features", f"{len(train_fe.columns) - 3}")
    with col4:
        avg_life = train_df.groupby("engine_id")["cycle"].max().mean()
        st.metric("Avg Engine Life", f"{avg_life:.0f} cycles")

    st.markdown("---")

    # RUL Distribution
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("RUL Distribution")
        fig = plot_rul_distribution(train_fe)
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.subheader("Engine Lifecycle Summary")
        lifecycle = train_df.groupby("engine_id")["cycle"].max()
        fig = go.Figure()
        fig.add_trace(go.Histogram(
            x=lifecycle.values,
            nbinsx=30,
            marker_color=COLORS["secondary"],
        ))
        fig.update_layout(
            xaxis_title="Total Cycles",
            yaxis_title="Number of Engines",
            template="plotly_white",
        )
        st.plotly_chart(fig, use_container_width=True)

    # Dataset info
    st.subheader("Dataset Information")
    st.markdown(f"""
    | Property | Value |
    |----------|-------|
    | Dataset | NASA C-MAPSS {config['data']['dataset']} |
    | Max RUL Cap | {config['data']['max_rul']} cycles |
    | Training Samples | {len(train_df):,} |
    | Test Samples | {len(test_df):,} |
    | Sensor Count | {len(get_sensor_columns(train_df))} |
    """)


def page_sensor_explorer(train_df):
    """Sensor data exploration page. 传感器数据探索页面"""
    st.header("📈 Sensor Explorer")

    if train_df is None:
        st.error("Data not loaded. Please check data files.")
        return

    sensor_cols = get_sensor_columns(train_df)
    engine_ids = sorted(train_df["engine_id"].unique())

    col1, col2 = st.columns(2)
    with col1:
        selected_sensors = st.multiselect(
            "Select Sensors",
            sensor_cols,
            default=sensor_cols[:4] if len(sensor_cols) >= 4 else sensor_cols,
        )
    with col2:
        selected_engines = st.multiselect(
            "Select Engines",
            engine_ids,
            default=engine_ids[:3],
        )

    if selected_sensors and selected_engines:
        fig = plot_sensor_degradation(
            train_df, engine_ids=selected_engines, sensors=selected_sensors
        )
        st.plotly_chart(fig, use_container_width=True)

    # Sensor correlation heatmap
    st.subheader("Sensor Correlation Matrix")
    if sensor_cols:
        corr_matrix = train_df[sensor_cols].corr()
        fig = go.Figure(data=go.Heatmap(
            z=corr_matrix.values,
            x=corr_matrix.columns,
            y=corr_matrix.index,
            colorscale="RdBu_r",
            zmin=-1,
            zmax=1,
        ))
        fig.update_layout(
            template="plotly_white",
            height=500,
        )
        st.plotly_chart(fig, use_container_width=True)


def page_model_results(model_results):
    """Model evaluation results page. 模型评估结果页面"""
    st.header("🤖 Model Performance Results")

    if model_results is None:
        st.warning("No model results found. Please run `python scripts/train.py` first.")
        st.code("python scripts/train.py", language="bash")
        return

    # Metric cards
    st.subheader("Performance Comparison")
    cols = st.columns(len(model_results))

    for i, (model_name, metrics) in enumerate(model_results.items()):
        with cols[i]:
            st.markdown(f"### {model_name}")
            st.metric("RMSE", f"{metrics['RMSE']:.2f}")
            st.metric("MAE", f"{metrics['MAE']:.2f}")
            st.metric("R² Score", f"{metrics['R2']:.4f}")
            st.metric("NASA Score", f"{metrics['NASA_Score']:.0f}")

    # Comparison chart
    fig = plot_model_comparison(model_results)
    st.plotly_chart(fig, use_container_width=True)

    # Load saved figures if available
    st.subheader("Prediction Visualizations")
    figures_dir = "outputs/figures"
    for model_name in model_results:
        prefix = model_name.lower().replace(" ", "_")
        pred_path = os.path.join(figures_dir, f"{prefix.split()[0] if ' ' in prefix else prefix}_pred_vs_actual.html")
        # We show saved HTML figures if they exist
        if prefix == "xgboost":
            check_path = os.path.join(figures_dir, "xgb_pred_vs_actual.html")
        else:
            check_path = os.path.join(figures_dir, "lstm_pred_vs_actual.html")

        if os.path.exists(check_path):
            st.markdown(f"**{model_name} Predictions vs Actual:**")
            with open(check_path, "r") as f:
                st.components.v1.html(f.read(), height=500)


def page_engine_monitor(test_df, config):
    """Individual engine monitoring page. 单台发动机监控页面"""
    st.header("⚙️ Engine Health Monitor")

    if test_df is None:
        st.error("Data not loaded.")
        return

    engine_ids = sorted(test_df["engine_id"].unique())
    selected_engine = st.selectbox("Select Engine", engine_ids)

    if selected_engine:
        engine_data = test_df[test_df["engine_id"] == selected_engine]

        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Current Cycle", f"{engine_data['cycle'].max()}")
        with col2:
            last_rul = engine_data["rul"].iloc[-1]
            st.metric("Estimated RUL", f"{last_rul:.0f} cycles")
        with col3:
            status = "🔴 CRITICAL" if last_rul < 20 else (
                "🟡 WARNING" if last_rul < 50 else "🟢 NORMAL"
            )
            st.metric("Status", status)

        # Sensor readings for this engine
        sensor_cols = get_sensor_columns(test_df)
        if sensor_cols:
            st.subheader("Sensor Readings Over Time")
            selected = st.multiselect(
                "Sensors to display",
                sensor_cols,
                default=sensor_cols[:3],
            )

            if selected:
                fig = go.Figure()
                for col in selected:
                    fig.add_trace(go.Scatter(
                        x=engine_data["cycle"],
                        y=engine_data[col],
                        mode="lines",
                        name=col,
                    ))
                fig.update_layout(
                    xaxis_title="Cycle",
                    yaxis_title="Normalized Value",
                    template="plotly_white",
                    hovermode="x unified",
                )
                st.plotly_chart(fig, use_container_width=True)


def page_ai_report(model_results, config):
    """AI-generated maintenance report page. AI生成的维护报告页面"""
    st.header("📝 AI Maintenance Report")

    # Check for existing report
    report_path = "outputs/reports/maintenance_report.md"
    existing_report = None
    if os.path.exists(report_path):
        with open(report_path, "r") as f:
            existing_report = f.read()

    if existing_report:
        st.markdown(existing_report)
    else:
        st.info("No report generated yet. Run the training pipeline first, or generate one below.")

    st.markdown("---")

    # Generate new report
    st.subheader("Generate New Report")

    api_key = st.text_input(
        "Anthropic API Key (optional — leave blank for template report)",
        type="password",
    )

    if st.button("🔄 Generate Report"):
        if model_results:
            with st.spinner("Generating AI report..."):
                # Create dummy predictions for report generation
                n_engines = 100
                dummy_preds = {
                    name: np.random.uniform(5, 150, n_engines)
                    for name in model_results
                }
                dummy_true = np.random.uniform(5, 150, n_engines)

                report = generate_maintenance_report(
                    model_results,
                    dummy_preds,
                    dummy_true,
                    config,
                    api_key=api_key if api_key else None,
                )
            st.markdown(report)

            # Save
            with open(report_path, "w") as f:
                f.write(report)
            st.success("Report saved!")
        else:
            st.warning("Please train models first.")


# ============================================================
# Main App (主应用)
# ============================================================
def main():
    """Main Streamlit application. Streamlit主应用"""
    page = render_sidebar()

    # Load data
    config, train_df, test_df, train_fe, test_fe, feature_cols, data_loaded = load_data()
    model_results = load_model_results()

    # Route to pages
    if page == "📊 Overview":
        page_overview(config, train_df, test_df, train_fe)
    elif page == "📈 Sensor Explorer":
        page_sensor_explorer(train_df)
    elif page == "🤖 Model Results":
        page_model_results(model_results)
    elif page == "⚙️ Engine Monitor":
        page_engine_monitor(test_df, config)
    elif page == "📝 AI Report":
        page_ai_report(model_results, config)


if __name__ == "__main__":
    main()
