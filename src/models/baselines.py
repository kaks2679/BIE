"""
Baseline models for comparison
Every ML model must beat these baselines
"""

import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error, mean_absolute_error, roc_auc_score, precision_score, recall_score
from typing import Dict


class BaselineModels:
    """Simple baseline models for productivity prediction"""
    
    @staticmethod
    def rolling_mean_baseline(
        y_train: pd.Series,
        y_test: pd.Series,
        window: int = 7
    ) -> Dict:
        """
        Rolling mean baseline for regression
        Predicts based on recent average
        """
        
        # Use last window values for prediction
        predictions = []
        
        # Combine train and test to get full history
        full_series = pd.concat([y_train, y_test])
        
        for i in range(len(y_train), len(full_series)):
            # Get last N values
            window_values = full_series.iloc[max(0, i-window):i]
            predictions.append(window_values.mean())
        
        predictions = np.array(predictions)
        
        # Evaluate
        rmse = np.sqrt(mean_squared_error(y_test, predictions))
        mae = mean_absolute_error(y_test, predictions)
        
        return {
            'model': 'Rolling Mean Baseline',
            'predictions': predictions,
            'rmse': rmse,
            'mae': mae
        }
    
    @staticmethod
    def rule_based_burnout_baseline(
        X_test: pd.DataFrame,
        y_test: pd.Series
    ) -> Dict:
        """
        Rule-based burnout classification baseline
        Uses simple thresholds on key metrics
        """
        
        # Rule-based classification
        predictions = []
        
        for _, row in X_test.iterrows():
            # Count risk factors
            risk_score = 0
            
            # Check stress
            if 'stress_level_mean_7d' in row and row['stress_level_mean_7d'] > 3.5:
                risk_score += 1
            
            # Check completion rate
            if 'completion_rate_mean_7d' in row and row['completion_rate_mean_7d'] < 0.6:
                risk_score += 1
            
            # Check overload
            if 'overload_index_mean_7d' in row and row['overload_index_mean_7d'] > 0.6:
                risk_score += 1
            
            # Check sleep deficit
            if 'sleep_deficit' in row and row['sleep_deficit'] < -2:
                risk_score += 1
            
            # Classify
            if risk_score == 0:
                predictions.append(0)  # low
            elif risk_score <= 2:
                predictions.append(1)  # medium
            else:
                predictions.append(2)  # high
        
        predictions = np.array(predictions)
        
        # Evaluate
        # Convert to binary for ROC-AUC (high risk vs not)
        y_binary = (y_test == 2).astype(int)
        pred_binary = (predictions == 2).astype(int)
        
        try:
            auc = roc_auc_score(y_binary, pred_binary)
        except:
            auc = np.nan
        
        precision = precision_score(y_test, predictions, average='weighted', zero_division=0)
        recall = recall_score(y_test, predictions, average='weighted', zero_division=0)
        
        return {
            'model': 'Rule-Based Baseline',
            'predictions': predictions,
            'auc': auc,
            'precision': precision,
            'recall': recall
        }
    
    @staticmethod
    def last_value_baseline(
        y_train: pd.Series,
        y_test: pd.Series
    ) -> Dict:
        """
        Last value baseline for time-series
        Predicts based on most recent value
        """
        
        # Combine train and test
        full_series = pd.concat([y_train, y_test])
        
        # Predict using previous value
        predictions = []
        
        for i in range(len(y_train), len(full_series)):
            predictions.append(full_series.iloc[i-1])
        
        predictions = np.array(predictions)
        
        # Evaluate
        rmse = np.sqrt(mean_squared_error(y_test, predictions))
        mae = mean_absolute_error(y_test, predictions)
        
        return {
            'model': 'Last Value Baseline',
            'predictions': predictions,
            'rmse': rmse,
            'mae': mae
        }
    
    @staticmethod
    def constant_baseline(
        y_train: pd.Series,
        y_test: pd.Series
    ) -> Dict:
        """
        Constant baseline - predicts training mean
        """
        
        mean_value = y_train.mean()
        predictions = np.full(len(y_test), mean_value)
        
        rmse = np.sqrt(mean_squared_error(y_test, predictions))
        mae = mean_absolute_error(y_test, predictions)
        
        return {
            'model': 'Constant Mean Baseline',
            'predictions': predictions,
            'rmse': rmse,
            'mae': mae
        }
