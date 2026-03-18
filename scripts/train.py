"""
train.py - Main Training Pipeline
主训练流水线

This is the entry point for training both XGBoost and LSTM models.
这是训练XGBoost和LSTM模型的入口点。

Usage:
  python scripts/train.py                    # Train both models
  python scripts/train.py --model xgboost    # Train XGBoost only
  python scripts/train.py --model lstm       # Train LSTM only
  python scripts/train.py --generate-sample  # Generate sample data first

Pipeline Flow (流水线流程):
  1. Load config (加载配置)
  2. Preprocess data (预处理数据)
  3. Feature engineering (特征工程)
  4. Train XGBoost model (训练XGBoost模型)
  5. Train LSTM model (训练LSTM模型)
  6. Evaluate both models (评估两个模型)
  7. Generate comparison report (生成对比报告)
  8. Generate AI maintenance report (生成AI维护报告)
  9. Save all outputs (保存所有输出)
"""

import os
import sys
import json
import argparse
import numpy as np

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data_loader import load_config, preprocess_pipeline
from src.feature_engineering import feature_engineering_pipeline, get_sensor_columns
from src.models.xgboost_model import XGBoostRULPredictor
from src.models.lstm_model import LSTMRULPredictor
from src.evaluation import evaluate_model, compare_models
from src.visualization import (
    plot_rul_distribution,
    plot_sensor_degradation,
    plot_training_history,
    plot_predictions_vs_actual,
    plot_prediction_error_distribution,
    plot_model_comparison,
    plot_feature_importance,
    save_all_figures,
)
from src.ai_report import generate_maintenance_report, save_report


def parse_args():
    parser = argparse.ArgumentParser(description="TurboSense Training Pipeline")
    parser.add_argument(
        "--model",
        choices=["xgboost", "lstm", "both"],
        default="both",
        help="Which model to train (default: both)",
    )
    parser.add_argument(
        "--generate-sample",
        action="store_true",
        help="Generate sample data before training",
    )
    parser.add_argument(
        "--config",
        default="config/config.yaml",
        help="Path to config file",
    )
    parser.add_argument(
        "--skip-report",
        action="store_true",
        help="Skip AI report generation",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    print("=" * 60)
    print("  TurboSense: Predictive Maintenance Training Pipeline")
    print("  涡轮传感：预测性维护训练流水线")
    print("=" * 60)

    # --- Step 0: Generate sample data if requested ---
    if args.generate_sample:
        from scripts.download_data import generate_sample_data
        generate_sample_data("data/raw")

    # --- Step 1: Load configuration ---
    print("\n[Step 1] Loading configuration...")
    config = load_config(args.config)
    output_cfg = config["output"]
    os.makedirs(output_cfg["figures_dir"], exist_ok=True)
    os.makedirs(output_cfg["models_dir"], exist_ok=True)
    os.makedirs(output_cfg["reports_dir"], exist_ok=True)

    # --- Step 2: Data preprocessing ---
    print("\n[Step 2] Preprocessing data...")
    train_df, test_df, scaler = preprocess_pipeline(config)

    # --- Step 3: Feature engineering ---
    print("\n[Step 3] Feature engineering...")
    train_fe, test_fe, feature_cols = feature_engineering_pipeline(
        train_df, test_df, config
    )

    # --- EDA Visualizations ---
    print("\n[Step 3b] Generating EDA visualizations...")
    figures = {}

    figures["rul_distribution"] = plot_rul_distribution(train_fe)
    
    sensor_cols = get_sensor_columns(train_fe)
    available_sensors = [s for s in ["s2", "s3", "s4", "s7"] if s in sensor_cols]
    if available_sensors:
        figures["sensor_degradation"] = plot_sensor_degradation(
            train_fe, engine_ids=[1, 5, 10], sensors=available_sensors
        )

    # ============================================================
    # Model Training & Evaluation
    # 模型训练与评估
    # ============================================================
    model_results = {}
    predictions = {}
    true_rul = None

    # --- Step 4: Train XGBoost ---
    if args.model in ["xgboost", "both"]:
        print("\n" + "=" * 60)
        print("  [Step 4] Training XGBoost Model")
        print("=" * 60)

        xgb_model = XGBoostRULPredictor(config)
        xgb_history = xgb_model.train(
            train_fe, feature_cols, val_split=config["data"]["val_split"]
        )

        # Predictions on test set (last cycle per engine)
        # 测试集预测（每台发动机的最后一个周期）
        xgb_preds = xgb_model.predict_last_cycle(test_fe)
        true_rul = xgb_model.get_true_rul_last_cycle(test_fe)

        # Evaluate
        xgb_metrics = evaluate_model(true_rul, xgb_preds, "XGBoost", config)
        model_results["XGBoost"] = xgb_metrics
        predictions["XGBoost"] = xgb_preds

        # Visualizations
        figures["xgb_training"] = plot_training_history(xgb_history, "XGBoost")
        figures["xgb_pred_vs_actual"] = plot_predictions_vs_actual(
            true_rul, xgb_preds, "XGBoost"
        )
        figures["xgb_error_dist"] = plot_prediction_error_distribution(
            true_rul, xgb_preds, "XGBoost"
        )
        figures["xgb_feature_importance"] = plot_feature_importance(
            xgb_model.get_top_features(20)
        )

        # Save model
        xgb_model.save(os.path.join(output_cfg["models_dir"], "xgboost_rul.json"))

    # --- Step 5: Train LSTM ---
    if args.model in ["lstm", "both"]:
        print("\n" + "=" * 60)
        print("  [Step 5] Training LSTM Model")
        print("=" * 60)

        lstm_model = LSTMRULPredictor(config)

        # LSTM uses raw sensor columns (not engineered features)
        # LSTM使用原始传感器列（不使用工程特征）
        # because LSTM can learn temporal features automatically
        # 因为LSTM可以自动学习时间特征
        sensor_cols_for_lstm = get_sensor_columns(train_df)
        op_cols = config["features"]["op_settings"]
        lstm_feature_cols = sensor_cols_for_lstm + op_cols

        lstm_history = lstm_model.train(
            train_df, lstm_feature_cols, val_split=config["data"]["val_split"]
        )

        # Predictions
        lstm_preds = lstm_model.predict_last_cycle(test_df)
        if true_rul is None:
            true_rul = lstm_model.get_true_rul_last_cycle(test_df)

        # Evaluate
        lstm_metrics = evaluate_model(true_rul, lstm_preds, "LSTM", config)
        model_results["LSTM"] = lstm_metrics
        predictions["LSTM"] = lstm_preds

        # Visualizations
        figures["lstm_training"] = plot_training_history(lstm_history, "LSTM")
        figures["lstm_pred_vs_actual"] = plot_predictions_vs_actual(
            true_rul, lstm_preds, "LSTM"
        )
        figures["lstm_error_dist"] = plot_prediction_error_distribution(
            true_rul, lstm_preds, "LSTM"
        )

        # Save model
        lstm_model.save(os.path.join(output_cfg["models_dir"], "lstm_rul.pt"))

    # --- Step 6: Model Comparison ---
    if len(model_results) > 1:
        print("\n[Step 6] Model comparison...")
        comparison_text = compare_models(model_results)
        figures["model_comparison"] = plot_model_comparison(model_results)

        # Save comparison results
        comparison_path = os.path.join(output_cfg["reports_dir"], "comparison.json")
        serializable_results = {
            k: {mk: float(mv) for mk, mv in v.items()}
            for k, v in model_results.items()
        }
        with open(comparison_path, "w") as f:
            json.dump(serializable_results, f, indent=2)

    # --- Step 7: AI Maintenance Report ---
    if not args.skip_report and true_rul is not None:
        print("\n[Step 7] Generating AI maintenance report...")
        report = generate_maintenance_report(
            model_results, predictions, true_rul, config
        )
        report_path = os.path.join(output_cfg["reports_dir"], "maintenance_report.md")
        save_report(report, report_path)

    # --- Step 8: Save all figures ---
    print("\n[Step 8] Saving visualizations...")
    save_all_figures(figures, output_cfg["figures_dir"])

    # --- Summary ---
    print("\n" + "=" * 60)
    print("  Training Pipeline Complete! 训练流水线完成!")
    print("=" * 60)
    print(f"  Models saved to:  {output_cfg['models_dir']}/")
    print(f"  Figures saved to: {output_cfg['figures_dir']}/")
    print(f"  Reports saved to: {output_cfg['reports_dir']}/")
    print()
    print("  Next steps:")
    print("    1. Review outputs in the outputs/ directory")
    print("    2. Launch the dashboard: streamlit run app/streamlit_app.py")
    print("=" * 60)


if __name__ == "__main__":
    main()
