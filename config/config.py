"""
Configuration file for Behavioral Intelligence Engine (BIE)
Centralizes all hyperparameters, paths, and constants
"""

import os
from pathlib import Path

# Project root
PROJECT_ROOT = Path(__file__).parent.parent

# Data paths
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"

# Model paths
MODELS_DIR = PROJECT_ROOT / "models"
TRAINED_MODELS_DIR = MODELS_DIR / "trained"

# Notebook paths
NOTEBOOKS_DIR = PROJECT_ROOT / "notebooks"

# Random seed for reproducibility
RANDOM_STATE = 42

# Data generation parameters
DATA_GEN_CONFIG = {
    "n_users": 10,
    "days_per_user": 365,
    "start_date": "2024-01-01",
    "archetypes": [
        "consistent_performer",
        "sprint_crash",
        "chronic_overload",
        "late_bloomer",
        "weekend_warrior"
    ]
}

# Feature engineering parameters
FEATURE_CONFIG = {
    "rolling_windows": [3, 7, 14, 30],
    "trend_window": 7,
    "min_observations": 7  # Minimum days of data before computing features
}

# Target engineering parameters
TARGET_CONFIG = {
    # Productivity score weights
    "productivity_weights": {
        "completion_rate": 0.4,
        "focus_minutes_norm": 0.3,
        "context_switches_norm": -0.2,
        "energy_level_norm": 0.1
    },
    
    # Burnout risk thresholds
    "burnout_thresholds": {
        "productivity_trend_7d": -0.15,  # 15% drop
        "stress_increase_7d": 0.3,       # 30% increase
        "sleep_deficit_7d": -1.0,        # 1 hour deficit
        "focus_drop_7d": -0.20           # 20% drop
    },
    
    # Performance drop prediction
    "performance_drop_threshold": 0.15,  # 15% drop
    "performance_drop_horizon": 7         # days ahead
}

# Model training parameters
MODEL_CONFIG = {
    "test_size": 0.15,
    "val_size": 0.15,
    
    # XGBoost parameters
    "xgb_params": {
        "n_estimators": 100,
        "max_depth": 6,
        "learning_rate": 0.1,
        "random_state": RANDOM_STATE,
        "n_jobs": -1
    },
    
    # LightGBM parameters
    "lgbm_params": {
        "n_estimators": 100,
        "max_depth": 6,
        "learning_rate": 0.1,
        "random_state": RANDOM_STATE,
        "n_jobs": -1,
        "verbose": -1
    }
}

# Evaluation parameters
EVAL_CONFIG = {
    "classification_threshold": 0.5,
    "precision_k": 10,  # For Precision@K in time-series
    "cv_folds": 5
}

# Insight generation parameters
INSIGHT_CONFIG = {
    "max_factors": 5,
    "min_impact_threshold": 0.05,
    "confidence_threshold": 0.7
}

# Ensure directories exist
for directory in [RAW_DATA_DIR, PROCESSED_DATA_DIR, TRAINED_MODELS_DIR]:
    directory.mkdir(parents=True, exist_ok=True)
