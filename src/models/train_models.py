"""
Model training and evaluation
Implements regression, classification, and time-series models
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, Ridge, Lasso, LogisticRegression
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import (
    mean_squared_error, mean_absolute_error, r2_score,
    roc_auc_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report
)
from sklearn.preprocessing import StandardScaler
import xgboost as xgb
import joblib
from typing import Dict, List, Tuple
import sys
from pathlib import Path

# Add config to path
sys.path.append(str(Path(__file__).parent.parent.parent))
from config.config import MODEL_CONFIG, RANDOM_STATE, TRAINED_MODELS_DIR


class ProductivityRegressors:
    """Regression models for productivity score prediction"""
    
    def __init__(self, random_state: int = RANDOM_STATE):
        self.random_state = random_state
        self.models = {}
        self.results = {}
        self.scaler = StandardScaler()
    
    def train_all(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        X_val: pd.DataFrame,
        y_val: pd.Series,
        scale_features: bool = True
    ) -> Dict:
        """Train all regression models and compare performance"""
        
        # Scale features if needed
        if scale_features:
            X_train_scaled = self.scaler.fit_transform(X_train)
            X_val_scaled = self.scaler.transform(X_val)
        else:
            X_train_scaled = X_train.values
            X_val_scaled = X_val.values
        
        print("\n" + "="*60)
        print("TRAINING PRODUCTIVITY REGRESSION MODELS")
        print("="*60)
        
        # 1. Linear Regression
        print("\n1. Training Linear Regression...")
        lr = LinearRegression()
        lr.fit(X_train_scaled, y_train)
        self.models['linear'] = lr
        self.results['linear'] = self._evaluate_regression(lr, X_val_scaled, y_val, "Linear Regression")
        
        # 2. Ridge Regression
        print("\n2. Training Ridge Regression...")
        ridge = Ridge(alpha=1.0, random_state=self.random_state)
        ridge.fit(X_train_scaled, y_train)
        self.models['ridge'] = ridge
        self.results['ridge'] = self._evaluate_regression(ridge, X_val_scaled, y_val, "Ridge Regression")
        
        # 3. Lasso Regression
        print("\n3. Training Lasso Regression...")
        lasso = Lasso(alpha=0.01, random_state=self.random_state)
        lasso.fit(X_train_scaled, y_train)
        self.models['lasso'] = lasso
        self.results['lasso'] = self._evaluate_regression(lasso, X_val_scaled, y_val, "Lasso Regression")
        
        # 4. Random Forest
        print("\n4. Training Random Forest Regressor...")
        rf = RandomForestRegressor(
            n_estimators=100,
            max_depth=10,
            random_state=self.random_state,
            n_jobs=-1
        )
        rf.fit(X_train, y_train)  # Tree models don't need scaling
        self.models['random_forest'] = rf
        self.results['random_forest'] = self._evaluate_regression(rf, X_val, y_val, "Random Forest")
        
        # 5. XGBoost
        print("\n5. Training XGBoost Regressor...")
        xgb_model = xgb.XGBRegressor(**MODEL_CONFIG['xgb_params'])
        xgb_model.fit(X_train, y_train)
        self.models['xgboost'] = xgb_model
        self.results['xgboost'] = self._evaluate_regression(xgb_model, X_val, y_val, "XGBoost")
        
        # Summary
        self._print_summary()
        
        return self.results
    
    def _evaluate_regression(
        self,
        model,
        X_val: np.ndarray,
        y_val: pd.Series,
        model_name: str
    ) -> Dict:
        """Evaluate regression model"""
        
        predictions = model.predict(X_val)
        
        rmse = np.sqrt(mean_squared_error(y_val, predictions))
        mae = mean_absolute_error(y_val, predictions)
        r2 = r2_score(y_val, predictions)
        
        print(f"   RMSE: {rmse:.4f}")
        print(f"   MAE:  {mae:.4f}")
        print(f"   R²:   {r2:.4f}")
        
        return {
            'model_name': model_name,
            'predictions': predictions,
            'rmse': rmse,
            'mae': mae,
            'r2': r2
        }
    
    def _print_summary(self):
        """Print comparison table"""
        
        print("\n" + "="*60)
        print("REGRESSION MODEL COMPARISON")
        print("="*60)
        print(f"{'Model':<25} {'RMSE':<12} {'MAE':<12} {'R²':<10}")
        print("-"*60)
        
        for model_name, results in self.results.items():
            print(f"{results['model_name']:<25} {results['rmse']:<12.4f} {results['mae']:<12.4f} {results['r2']:<10.4f}")
        
        print("="*60)
    
    def get_best_model(self) -> Tuple[str, any, Dict]:
        """Get best model based on RMSE"""
        
        best_name = min(self.results.keys(), key=lambda k: self.results[k]['rmse'])
        return best_name, self.models[best_name], self.results[best_name]
    
    def save_models(self, prefix: str = "productivity"):
        """Save trained models"""
        
        for name, model in self.models.items():
            path = TRAINED_MODELS_DIR / f"{prefix}_{name}.joblib"
            joblib.dump(model, path)
            print(f"Saved {name} to {path}")
        
        # Save scaler
        scaler_path = TRAINED_MODELS_DIR / f"{prefix}_scaler.joblib"
        joblib.dump(self.scaler, scaler_path)


class BurnoutClassifiers:
    """Classification models for burnout risk prediction"""
    
    def __init__(self, random_state: int = RANDOM_STATE):
        self.random_state = random_state
        self.models = {}
        self.results = {}
        self.scaler = StandardScaler()
    
    def train_all(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        X_val: pd.DataFrame,
        y_val: pd.Series,
        scale_features: bool = True
    ) -> Dict:
        """Train all classification models"""
        
        # Scale features if needed
        if scale_features:
            X_train_scaled = self.scaler.fit_transform(X_train)
            X_val_scaled = self.scaler.transform(X_val)
        else:
            X_train_scaled = X_train.values
            X_val_scaled = X_val.values
        
        print("\n" + "="*60)
        print("TRAINING BURNOUT CLASSIFICATION MODELS")
        print("="*60)
        
        # 1. Logistic Regression
        print("\n1. Training Logistic Regression...")
        lr = LogisticRegression(
            max_iter=1000,
            random_state=self.random_state,
            class_weight='balanced'
        )
        lr.fit(X_train_scaled, y_train)
        self.models['logistic'] = lr
        self.results['logistic'] = self._evaluate_classification(
            lr, X_train_scaled, X_val_scaled, y_train, y_val, "Logistic Regression"
        )
        
        # 2. Random Forest
        print("\n2. Training Random Forest Classifier...")
        rf = RandomForestClassifier(
            n_estimators=100,
            max_depth=10,
            random_state=self.random_state,
            class_weight='balanced',
            n_jobs=-1
        )
        rf.fit(X_train, y_train)
        self.models['random_forest'] = rf
        self.results['random_forest'] = self._evaluate_classification(
            rf, X_train, X_val, y_train, y_val, "Random Forest"
        )
        
        # 3. XGBoost
        print("\n3. Training XGBoost Classifier...")
        
        # Calculate scale_pos_weight for imbalanced classes
        scale_pos_weight = (y_train == 0).sum() / (y_train == 2).sum()
        
        xgb_model = xgb.XGBClassifier(
            **MODEL_CONFIG['xgb_params'],
            objective='multi:softprob',
            num_class=3
        )
        xgb_model.fit(X_train, y_train)
        self.models['xgboost'] = xgb_model
        self.results['xgboost'] = self._evaluate_classification(
            xgb_model, X_train, X_val, y_train, y_val, "XGBoost"
        )
        
        # Summary
        self._print_summary()
        
        return self.results
    
    def _evaluate_classification(
        self,
        model,
        X_train: np.ndarray,
        X_val: np.ndarray,
        y_train: pd.Series,
        y_val: pd.Series,
        model_name: str
    ) -> Dict:
        """Evaluate classification model"""
        
        # Predictions
        y_pred = model.predict(X_val)
        y_pred_proba = model.predict_proba(X_val)
        
        # Metrics
        precision = precision_score(y_val, y_pred, average='weighted', zero_division=0)
        recall = recall_score(y_val, y_pred, average='weighted', zero_division=0)
        f1 = f1_score(y_val, y_pred, average='weighted', zero_division=0)
        
        # ROC-AUC for high burnout risk (binary: high vs not high)
        y_binary = (y_val == 2).astype(int)
        y_pred_binary_proba = y_pred_proba[:, 2] if y_pred_proba.shape[1] == 3 else y_pred_proba[:, 1]
        
        try:
            auc = roc_auc_score(y_binary, y_pred_binary_proba)
        except:
            auc = np.nan
        
        print(f"   Precision: {precision:.4f}")
        print(f"   Recall:    {recall:.4f}")
        print(f"   F1 Score:  {f1:.4f}")
        print(f"   ROC-AUC:   {auc:.4f}")
        
        # Confusion matrix
        cm = confusion_matrix(y_val, y_pred)
        
        return {
            'model_name': model_name,
            'predictions': y_pred,
            'predictions_proba': y_pred_proba,
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'auc': auc,
            'confusion_matrix': cm
        }
    
    def _print_summary(self):
        """Print comparison table"""
        
        print("\n" + "="*60)
        print("CLASSIFICATION MODEL COMPARISON")
        print("="*60)
        print(f"{'Model':<25} {'Precision':<12} {'Recall':<12} {'F1':<12} {'AUC':<10}")
        print("-"*60)
        
        for model_name, results in self.results.items():
            print(f"{results['model_name']:<25} {results['precision']:<12.4f} {results['recall']:<12.4f} {results['f1']:<12.4f} {results['auc']:<10.4f}")
        
        print("="*60)
    
    def get_best_model(self) -> Tuple[str, any, Dict]:
        """Get best model based on F1 score"""
        
        best_name = max(self.results.keys(), key=lambda k: self.results[k]['f1'])
        return best_name, self.models[best_name], self.results[best_name]
    
    def save_models(self, prefix: str = "burnout"):
        """Save trained models"""
        
        for name, model in self.models.items():
            path = TRAINED_MODELS_DIR / f"{prefix}_{name}.joblib"
            joblib.dump(model, path)
            print(f"Saved {name} to {path}")
        
        # Save scaler
        scaler_path = TRAINED_MODELS_DIR / f"{prefix}_scaler.joblib"
        joblib.dump(self.scaler, scaler_path)


class PerformanceDropPredictor:
    """Binary classification for performance drop prediction"""
    
    def __init__(self, random_state: int = RANDOM_STATE):
        self.random_state = random_state
        self.models = {}
        self.results = {}
        self.scaler = StandardScaler()
    
    def train_all(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        X_val: pd.DataFrame,
        y_val: pd.Series
    ) -> Dict:
        """Train models for performance drop prediction"""
        
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_val_scaled = self.scaler.transform(X_val)
        
        print("\n" + "="*60)
        print("TRAINING PERFORMANCE DROP PREDICTION MODELS")
        print("="*60)
        
        # 1. Logistic Regression
        print("\n1. Training Logistic Regression...")
        lr = LogisticRegression(
            max_iter=1000,
            random_state=self.random_state,
            class_weight='balanced'
        )
        lr.fit(X_train_scaled, y_train)
        self.models['logistic'] = lr
        self.results['logistic'] = self._evaluate_binary(
            lr, X_val_scaled, y_val, "Logistic Regression"
        )
        
        # 2. XGBoost
        print("\n2. Training XGBoost Classifier...")
        xgb_model = xgb.XGBClassifier(
            **MODEL_CONFIG['xgb_params'],
            scale_pos_weight=(y_train == 0).sum() / (y_train == 1).sum()
        )
        xgb_model.fit(X_train, y_train)
        self.models['xgboost'] = xgb_model
        self.results['xgboost'] = self._evaluate_binary(
            xgb_model, X_val, y_val, "XGBoost"
        )
        
        self._print_summary()
        
        return self.results
    
    def _evaluate_binary(self, model, X_val, y_val, model_name: str) -> Dict:
        """Evaluate binary classification"""
        
        y_pred = model.predict(X_val)
        y_pred_proba = model.predict_proba(X_val)[:, 1]
        
        precision = precision_score(y_val, y_pred, zero_division=0)
        recall = recall_score(y_val, y_pred, zero_division=0)
        f1 = f1_score(y_val, y_pred, zero_division=0)
        auc = roc_auc_score(y_val, y_pred_proba)
        
        print(f"   Precision: {precision:.4f}")
        print(f"   Recall:    {recall:.4f}")
        print(f"   F1 Score:  {f1:.4f}")
        print(f"   ROC-AUC:   {auc:.4f}")
        
        return {
            'model_name': model_name,
            'predictions': y_pred,
            'predictions_proba': y_pred_proba,
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'auc': auc
        }
    
    def _print_summary(self):
        """Print comparison"""
        
        print("\n" + "="*60)
        print("PERFORMANCE DROP PREDICTION COMPARISON")
        print("="*60)
        print(f"{'Model':<25} {'Precision':<12} {'Recall':<12} {'F1':<12} {'AUC':<10}")
        print("-"*60)
        
        for model_name, results in self.results.items():
            print(f"{results['model_name']:<25} {results['precision']:<12.4f} {results['recall']:<12.4f} {results['f1']:<12.4f} {results['auc']:<10.4f}")
        
        print("="*60)
    
    def get_best_model(self) -> Tuple[str, any, Dict]:
        """Get best model based on AUC"""
        
        best_name = max(self.results.keys(), key=lambda k: self.results[k]['auc'])
        return best_name, self.models[best_name], self.results[best_name]
    
    def save_models(self, prefix: str = "performance_drop"):
        """Save trained models"""
        
        for name, model in self.models.items():
            path = TRAINED_MODELS_DIR / f"{prefix}_{name}.joblib"
            joblib.dump(model, path)
            print(f"Saved {name} to {path}")
        
        scaler_path = TRAINED_MODELS_DIR / f"{prefix}_scaler.joblib"
        joblib.dump(self.scaler, scaler_path)
