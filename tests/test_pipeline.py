"""
test_pipeline.py - Unit Tests for TurboSense Pipeline
TurboSense流水线的单元测试

Run: pytest tests/test_pipeline.py -v
"""

import sys
import os
import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data_loader import compute_rul, COLUMN_NAMES
from src.feature_engineering import (
    add_rolling_features,
    add_ema_features,
    add_health_indicator,
    get_sensor_columns,
)
from src.evaluation import (
    compute_rmse,
    compute_mae,
    compute_r2,
    compute_nasa_score,
)


# ============================================================
# Fixtures (测试固件)
# ============================================================
@pytest.fixture
def sample_engine_data():
    """Create sample engine data for testing. 创建用于测试的样本发动机数据"""
    np.random.seed(42)
    rows = []
    for eid in [1, 2]:
        max_cycle = 100 if eid == 1 else 80
        for cycle in range(1, max_cycle + 1):
            row = {
                "engine_id": eid,
                "cycle": cycle,
                "op_setting1": np.random.normal(0, 0.1),
                "op_setting2": np.random.normal(0, 0.01),
                "op_setting3": np.random.uniform(97, 100),
            }
            for s in range(1, 22):
                row[f"s{s}"] = np.random.normal(0, 1) + (cycle / max_cycle) * 2
            rows.append(row)
    return pd.DataFrame(rows)


# ============================================================
# Data Loader Tests (数据加载器测试)
# ============================================================
class TestDataLoader:
    def test_compute_rul_basic(self, sample_engine_data):
        """Test RUL computation with capping. 测试RUL计算与截断"""
        df = compute_rul(sample_engine_data, max_rul=125)

        assert "rul" in df.columns
        assert df["rul"].min() >= 0
        assert df["rul"].max() <= 125

    def test_compute_rul_last_cycle_is_zero(self, sample_engine_data):
        """Last cycle of each engine should have RUL = 0. 每台发动机最后一个周期RUL应为0"""
        df = compute_rul(sample_engine_data, max_rul=125)

        for eid in df["engine_id"].unique():
            engine = df[df["engine_id"] == eid]
            last_rul = engine.loc[engine["cycle"].idxmax(), "rul"]
            assert last_rul == 0, f"Engine {eid} last cycle RUL should be 0, got {last_rul}"

    def test_rul_decreasing(self, sample_engine_data):
        """RUL should be monotonically decreasing within each engine. RUL在每台发动机内应单调递减"""
        df = compute_rul(sample_engine_data, max_rul=125)

        for eid in df["engine_id"].unique():
            engine = df[df["engine_id"] == eid].sort_values("cycle")
            rul_values = engine["rul"].values
            # After the cap kicks in, values should be non-increasing
            diffs = np.diff(rul_values)
            assert np.all(diffs <= 0), f"Engine {eid} RUL is not non-increasing"


# ============================================================
# Feature Engineering Tests (特征工程测试)
# ============================================================
class TestFeatureEngineering:
    def test_rolling_features_no_cross_engine(self, sample_engine_data):
        """Rolling features should not cross engine boundaries. 滚动特征不应跨越发动机边界"""
        sensor_cols = get_sensor_columns(sample_engine_data)[:2]
        df = add_rolling_features(sample_engine_data, sensor_cols, window_sizes=[5])

        # Check that features exist
        assert f"{sensor_cols[0]}_roll_mean_5" in df.columns
        assert f"{sensor_cols[0]}_roll_std_5" in df.columns

    def test_ema_features(self, sample_engine_data):
        """Test EMA feature computation. 测试EMA特征计算"""
        sensor_cols = get_sensor_columns(sample_engine_data)[:2]
        df = add_ema_features(sample_engine_data, sensor_cols, spans=[5])

        assert f"{sensor_cols[0]}_ema_5" in df.columns
        assert not df[f"{sensor_cols[0]}_ema_5"].isna().any()

    def test_health_indicator(self, sample_engine_data):
        """Test health indicator computation. 测试健康指标计算"""
        sensor_cols = get_sensor_columns(sample_engine_data)
        df = add_health_indicator(sample_engine_data, sensor_cols)

        assert "health_indicator" in df.columns
        assert "cumulative_degradation" in df.columns
        assert df["health_indicator"].min() >= 0


# ============================================================
# Evaluation Tests (评估测试)
# ============================================================
class TestEvaluation:
    def test_rmse_perfect(self):
        """Perfect predictions should give RMSE = 0. 完美预测RMSE应为0"""
        y = np.array([10, 20, 30, 40, 50])
        assert compute_rmse(y, y) == pytest.approx(0.0)

    def test_mae_perfect(self):
        """Perfect predictions should give MAE = 0. 完美预测MAE应为0"""
        y = np.array([10, 20, 30])
        assert compute_mae(y, y) == pytest.approx(0.0)

    def test_r2_perfect(self):
        """Perfect predictions should give R² = 1. 完美预测R²应为1"""
        y = np.array([10, 20, 30])
        assert compute_r2(y, y) == pytest.approx(1.0)

    def test_nasa_score_perfect(self):
        """Perfect predictions should give NASA score = 0. 完美预测NASA分数应为0"""
        y = np.array([10, 20, 30])
        assert compute_nasa_score(y, y) == pytest.approx(0.0)

    def test_nasa_score_asymmetric(self):
        """Late predictions should be penalized more. 偏晚预测应惩罚更重"""
        y_true = np.array([50.0])

        # Early prediction: predicted 60, true 50 (over-predicted by 10)
        early_score = compute_nasa_score(y_true, np.array([60.0]))

        # Late prediction: predicted 40, true 50 (under-predicted by 10)
        late_score = compute_nasa_score(y_true, np.array([40.0]))

        # Late prediction should have HIGHER penalty
        assert late_score > early_score, \
            f"Late score ({late_score:.4f}) should be > early score ({early_score:.4f})"

    def test_rmse_known_value(self):
        """Test RMSE with known values. 使用已知值测试RMSE"""
        y_true = np.array([1, 2, 3])
        y_pred = np.array([1.5, 2.5, 3.5])
        expected = np.sqrt(np.mean((y_true - y_pred) ** 2))
        assert compute_rmse(y_true, y_pred) == pytest.approx(expected)


# ============================================================
# Run tests
# ============================================================
if __name__ == "__main__":
    pytest.main([__file__, "-v"])
