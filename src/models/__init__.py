"""
models/ - Machine Learning Models for RUL Prediction
RUL预测的机器学习模型

Contains:
- XGBoost: Gradient boosted trees (tabular features approach)
- LSTM: Long Short-Term Memory neural network (sequence approach)
- Model comparison utilities
"""

from .xgboost_model import XGBoostRULPredictor
from .lstm_model import LSTMRULPredictor
