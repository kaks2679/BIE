"""
Model explainability and interpretation
Uses SHAP, feature importance, and error analysis
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import shap
from typing import Dict, List, Tuple
import sys
from pathlib import Path

# Add config to path
sys.path.append(str(Path(__file__).parent.parent.parent))
from config.config import RANDOM_STATE


class ModelExplainer:
    """Explain model predictions using SHAP and feature importance"""
    
    def __init__(self, model, model_type: str = 'tree'):
        """
        Args:
            model: Trained model
            model_type: 'tree' for tree-based models, 'linear' for linear models
        """
        self.model = model
        self.model_type = model_type
        self.explainer = None
        self.shap_values = None
    
    def explain(
        self,
        X: pd.DataFrame,
        sample_size: int = 100
    ) -> Dict:
        """
        Generate explanations for model predictions
        
        Args:
            X: Feature matrix
            sample_size: Number of samples to use for SHAP (computational efficiency)
        
        Returns:
            Dictionary with explanation results
        """
        
        print(f"\nGenerating SHAP explanations (using {sample_size} samples)...")
        
        # Sample data if too large
        if len(X) > sample_size:
            X_sample = X.sample(n=sample_size, random_state=RANDOM_STATE)
        else:
            X_sample = X
        
        # Create explainer based on model type
        if self.model_type == 'tree':
            self.explainer = shap.TreeExplainer(self.model)
        else:
            self.explainer = shap.LinearExplainer(self.model, X_sample)
        
        # Calculate SHAP values
        self.shap_values = self.explainer.shap_values(X_sample)
        
        # Get feature importance
        if hasattr(self.model, 'feature_importances_'):
            feature_importance = self.model.feature_importances_
        else:
            # For linear models, use absolute coefficients
            if hasattr(self.model, 'coef_'):
                feature_importance = np.abs(self.model.coef_).flatten()
            else:
                feature_importance = None
        
        # Create importance DataFrame
        if feature_importance is not None:
            importance_df = pd.DataFrame({
                'feature': X.columns,
                'importance': feature_importance
            }).sort_values('importance', ascending=False)
        else:
            importance_df = None
        
        print("✓ SHAP explanations generated")
        
        return {
            'explainer': self.explainer,
            'shap_values': self.shap_values,
            'feature_importance': importance_df,
            'X_sample': X_sample
        }
    
    def plot_summary(
        self,
        explanation_results: Dict,
        max_display: int = 20,
        figsize: Tuple = (10, 8)
    ):
        """Plot SHAP summary"""
        
        plt.figure(figsize=figsize)
        
        # Handle multi-output case (e.g., multi-class classification)
        shap_values = explanation_results['shap_values']
        X_sample = explanation_results['X_sample']
        
        if isinstance(shap_values, list):
            # Multi-class: plot for highest class only
            shap_values = shap_values[0]
        
        shap.summary_plot(
            shap_values,
            X_sample,
            max_display=max_display,
            show=False
        )
        
        plt.tight_layout()
        plt.title("SHAP Summary Plot - Feature Impact on Predictions", fontsize=14, pad=20)
        
        return plt.gcf()
    
    def plot_feature_importance(
        self,
        importance_df: pd.DataFrame,
        top_n: int = 20,
        figsize: Tuple = (10, 8)
    ):
        """Plot feature importance"""
        
        if importance_df is None:
            print("No feature importance available for this model")
            return None
        
        fig, ax = plt.subplots(figsize=figsize)
        
        top_features = importance_df.head(top_n)
        
        sns.barplot(
            data=top_features,
            y='feature',
            x='importance',
            palette='viridis',
            ax=ax
        )
        
        ax.set_title(f'Top {top_n} Feature Importances', fontsize=14, fontweight='bold')
        ax.set_xlabel('Importance Score', fontsize=12)
        ax.set_ylabel('Feature', fontsize=12)
        
        plt.tight_layout()
        
        return fig
    
    def get_top_features(
        self,
        importance_df: pd.DataFrame,
        n: int = 10
    ) -> List[str]:
        """Get list of top N most important features"""
        
        if importance_df is None:
            return []
        
        return importance_df.head(n)['feature'].tolist()


class ErrorAnalyzer:
    """Analyze model errors and identify failure patterns"""
    
    @staticmethod
    def analyze_regression_errors(
        y_true: pd.Series,
        y_pred: np.ndarray,
        X: pd.DataFrame,
        metadata: pd.DataFrame = None
    ) -> Dict:
        """
        Analyze regression errors
        
        Args:
            y_true: True target values
            y_pred: Predicted values
            X: Features
            metadata: Additional metadata (e.g., user_id, archetype)
        
        Returns:
            Dictionary with error analysis results
        """
        
        print("\nPerforming error analysis...")
        
        # Calculate errors
        errors = y_true - y_pred
        abs_errors = np.abs(errors)
        
        # Summary statistics
        error_stats = {
            'mean_error': errors.mean(),
            'std_error': errors.std(),
            'mean_abs_error': abs_errors.mean(),
            'max_abs_error': abs_errors.max(),
            'rmse': np.sqrt((errors ** 2).mean())
        }
        
        # Create error DataFrame
        error_df = pd.DataFrame({
            'true': y_true.values,
            'pred': y_pred,
            'error': errors.values,
            'abs_error': abs_errors
        })
        
        # Add metadata if available
        if metadata is not None:
            for col in metadata.columns:
                error_df[col] = metadata[col].values
        
        # Identify high-error cases
        high_error_threshold = error_stats['mean_abs_error'] + 2 * error_stats['std_error']
        high_error_mask = abs_errors > high_error_threshold
        high_error_cases = error_df[high_error_mask]
        
        print(f"  Mean absolute error: {error_stats['mean_abs_error']:.4f}")
        print(f"  RMSE: {error_stats['rmse']:.4f}")
        print(f"  High-error cases: {len(high_error_cases)} ({len(high_error_cases)/len(error_df)*100:.1f}%)")
        
        # Error by archetype (if available)
        if metadata is not None and 'archetype' in metadata.columns:
            error_by_archetype = error_df.groupby('archetype')['abs_error'].agg(['mean', 'std', 'count'])
            print(f"\nError by archetype:")
            print(error_by_archetype)
        else:
            error_by_archetype = None
        
        return {
            'error_stats': error_stats,
            'error_df': error_df,
            'high_error_cases': high_error_cases,
            'error_by_archetype': error_by_archetype
        }
    
    @staticmethod
    def analyze_classification_errors(
        y_true: pd.Series,
        y_pred: np.ndarray,
        X: pd.DataFrame,
        metadata: pd.DataFrame = None,
        class_names: List[str] = None
    ) -> Dict:
        """
        Analyze classification errors
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            X: Features
            metadata: Additional metadata
            class_names: Names of classes
        
        Returns:
            Dictionary with error analysis results
        """
        
        print("\nPerforming error analysis...")
        
        # Identify misclassifications
        correct_mask = y_true == y_pred
        accuracy = correct_mask.mean()
        
        # Create error DataFrame
        error_df = pd.DataFrame({
            'true': y_true.values,
            'pred': y_pred,
            'correct': correct_mask
        })
        
        # Add metadata if available
        if metadata is not None:
            for col in metadata.columns:
                error_df[col] = metadata[col].values
        
        # Misclassification patterns
        misclassified = error_df[~correct_mask]
        
        print(f"  Accuracy: {accuracy:.4f}")
        print(f"  Misclassified: {len(misclassified)} ({len(misclassified)/len(error_df)*100:.1f}%)")
        
        # Error by archetype (if available)
        if metadata is not None and 'archetype' in metadata.columns:
            error_by_archetype = error_df.groupby('archetype')['correct'].agg(['mean', 'count'])
            error_by_archetype.columns = ['accuracy', 'count']
            print(f"\nAccuracy by archetype:")
            print(error_by_archetype)
        else:
            error_by_archetype = None
        
        # Confusion patterns
        if class_names is not None:
            confusion_patterns = pd.crosstab(
                error_df['true'],
                error_df['pred'],
                rownames=['True'],
                colnames=['Predicted']
            )
            print(f"\nConfusion patterns:")
            print(confusion_patterns)
        else:
            confusion_patterns = None
        
        return {
            'accuracy': accuracy,
            'error_df': error_df,
            'misclassified': misclassified,
            'error_by_archetype': error_by_archetype,
            'confusion_patterns': confusion_patterns
        }
    
    @staticmethod
    def plot_residuals(
        y_true: pd.Series,
        y_pred: np.ndarray,
        figsize: Tuple = (12, 5)
    ):
        """Plot residual analysis for regression"""
        
        fig, axes = plt.subplots(1, 2, figsize=figsize)
        
        errors = y_true - y_pred
        
        # Residual plot
        axes[0].scatter(y_pred, errors, alpha=0.5, s=30)
        axes[0].axhline(y=0, color='r', linestyle='--', linewidth=2)
        axes[0].set_xlabel('Predicted Values', fontsize=12)
        axes[0].set_ylabel('Residuals', fontsize=12)
        axes[0].set_title('Residual Plot', fontsize=14, fontweight='bold')
        axes[0].grid(True, alpha=0.3)
        
        # Distribution of residuals
        axes[1].hist(errors, bins=30, edgecolor='black', alpha=0.7)
        axes[1].axvline(x=0, color='r', linestyle='--', linewidth=2)
        axes[1].set_xlabel('Residuals', fontsize=12)
        axes[1].set_ylabel('Frequency', fontsize=12)
        axes[1].set_title('Distribution of Residuals', fontsize=14, fontweight='bold')
        axes[1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        return fig
    
    @staticmethod
    def plot_prediction_vs_actual(
        y_true: pd.Series,
        y_pred: np.ndarray,
        figsize: Tuple = (8, 8)
    ):
        """Plot predicted vs actual values"""
        
        fig, ax = plt.subplots(figsize=figsize)
        
        ax.scatter(y_true, y_pred, alpha=0.5, s=30)
        
        # Perfect prediction line
        min_val = min(y_true.min(), y_pred.min())
        max_val = max(y_true.max(), y_pred.max())
        ax.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2, label='Perfect Prediction')
        
        ax.set_xlabel('Actual Values', fontsize=12)
        ax.set_ylabel('Predicted Values', fontsize=12)
        ax.set_title('Predicted vs Actual', fontsize=14, fontweight='bold')
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        return fig
