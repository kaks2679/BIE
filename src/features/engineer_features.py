"""
Feature engineering for behavioral time-series data
Creates temporal, behavioral, cognitive load, recovery, and momentum features
"""

import numpy as np
import pandas as pd
from typing import List, Dict
import sys
from pathlib import Path

# Add config to path
sys.path.append(str(Path(__file__).parent.parent.parent))
from config.config import FEATURE_CONFIG, TARGET_CONFIG, RAW_DATA_DIR, PROCESSED_DATA_DIR


class BehavioralFeatureEngineer:
    """Engineer features from raw behavioral data"""
    
    def __init__(self, config: Dict = None):
        self.config = config or FEATURE_CONFIG
        self.rolling_windows = self.config['rolling_windows']
        self.trend_window = self.config['trend_window']
        self.min_observations = self.config['min_observations']
    
    def engineer_all_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Apply all feature engineering transformations
        
        Args:
            df: Raw behavioral data (must be sorted by user_id, date)
        
        Returns:
            DataFrame with engineered features
        """
        
        print("Starting feature engineering...")
        
        # Make a copy to avoid modifying original
        df = df.copy()
        
        # Ensure proper sorting
        df = df.sort_values(['user_id', 'date']).reset_index(drop=True)
        
        # 1. Temporal features
        print("  → Computing temporal features...")
        df = self._add_temporal_features(df)
        
        # 2. Behavioral ratio features
        print("  → Computing behavioral ratios...")
        df = self._add_behavioral_ratios(df)
        
        # 3. Cognitive load features
        print("  → Computing cognitive load features...")
        df = self._add_cognitive_load_features(df)
        
        # 4. Recovery features
        print("  → Computing recovery features...")
        df = self._add_recovery_features(df)
        
        # 5. Momentum features
        print("  → Computing momentum features...")
        df = self._add_momentum_features(df)
        
        # 6. Rolling statistics
        print("  → Computing rolling statistics...")
        df = self._add_rolling_statistics(df)
        
        # 7. Trend features
        print("  → Computing trend features...")
        df = self._add_trend_features(df)
        
        print(f"✓ Feature engineering complete. Total features: {len(df.columns)}")
        
        return df
    
    def _add_temporal_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add time-based features"""
        
        df['day_of_week'] = df['date'].dt.dayofweek
        df['is_weekend'] = (df['day_of_week'] >= 5).astype(int)
        df['week_of_year'] = df['date'].dt.isocalendar().week
        df['month'] = df['date'].dt.month
        df['day_of_month'] = df['date'].dt.day
        
        # Days since start (per user)
        df['days_since_start'] = df.groupby('user_id').cumcount()
        
        return df
    
    def _add_behavioral_ratios(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add behavioral ratio features"""
        
        # Focus ratio (focus time / active time)
        df['focus_ratio'] = df['focus_minutes'] / (df['active_hours'] * 60).replace(0, 1)
        df['focus_ratio'] = df['focus_ratio'].clip(0, 1)
        
        # Idle ratio
        df['idle_ratio'] = df['idle_minutes'] / (df['active_hours'] * 60).replace(0, 1)
        df['idle_ratio'] = df['idle_ratio'].clip(0, 1)
        
        # Task efficiency (tasks completed per active hour)
        df['task_efficiency'] = df['tasks_completed'] / df['active_hours'].replace(0, 1)
        
        # Interrupt rate (interruptions per active hour)
        df['interrupt_rate'] = df['interruptions'] / df['active_hours'].replace(0, 1)
        
        # Context switch density
        df['context_switch_density'] = df['context_switches'] / df['active_hours'].replace(0, 1)
        
        # Note productivity
        df['note_productivity'] = df['notes_volume'] / df['active_hours'].replace(0, 1)
        
        return df
    
    def _add_cognitive_load_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add cognitive load indicators"""
        
        # Task pressure (tasks planned per active hour)
        df['task_pressure'] = df['tasks_planned'] / df['active_hours'].replace(0, 1)
        
        # Overload index (combination of multiple factors)
        # Normalized to 0-1 scale
        df['overload_index'] = (
            0.3 * (df['task_pressure'] / df['task_pressure'].max()) +
            0.3 * (df['context_switches'] / df['context_switches'].max()) +
            0.2 * (df['interruptions'] / df['interruptions'].max()) +
            0.2 * (1 - df['completion_rate'])
        )
        
        # Complexity score (estimated task complexity)
        df['complexity_score'] = (
            df['focus_minutes'] / df['tasks_completed'].replace(0, 1)
        ) / 60  # Focus hours per task
        
        return df
    
    def _add_recovery_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add recovery and rest indicators"""
        
        # Sleep deviation from user's baseline
        df['sleep_baseline'] = df.groupby('user_id')['sleep_hours'].transform(
            lambda x: x.rolling(window=30, min_periods=7).mean()
        )
        df['sleep_deviation'] = df['sleep_hours'] - df['sleep_baseline']
        
        # Rest quality index
        df['rest_quality'] = (
            0.5 * (df['sleep_hours'] / 8).clip(0, 1.5) +
            0.3 * (1 - df['idle_ratio']) +
            0.2 * (df['energy_level'] / 5)
        )
        
        # Recovery deficit (cumulative sleep debt)
        df['sleep_deficit'] = df.groupby('user_id')['sleep_deviation'].transform(
            lambda x: x.rolling(window=7, min_periods=3).sum()
        )
        
        return df
    
    def _add_momentum_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add momentum and consistency features"""
        
        # Task completion streak
        df['completion_streak'] = self._calculate_streak(
            df, 'user_id', 'completion_rate', threshold=0.7
        )
        
        # High performance streak
        df['high_performance_streak'] = self._calculate_streak(
            df, 'user_id', 'focus_minutes', threshold=240
        )
        
        # Consistency score (inverse of volatility)
        df['completion_consistency'] = df.groupby('user_id')['completion_rate'].transform(
            lambda x: 1 / (1 + x.rolling(window=7, min_periods=3).std())
        )
        
        return df
    
    def _add_rolling_statistics(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add rolling mean and std for key metrics"""
        
        key_metrics = [
            'completion_rate',
            'focus_minutes',
            'context_switches',
            'energy_level',
            'stress_level',
            'mood_score',
            'task_efficiency',
            'overload_index'
        ]
        
        for metric in key_metrics:
            for window in self.rolling_windows:
                # Rolling mean
                df[f'{metric}_mean_{window}d'] = df.groupby('user_id')[metric].transform(
                    lambda x: x.rolling(window=window, min_periods=max(1, window//2)).mean()
                )
                
                # Rolling std (volatility)
                df[f'{metric}_std_{window}d'] = df.groupby('user_id')[metric].transform(
                    lambda x: x.rolling(window=window, min_periods=max(1, window//2)).std()
                )
        
        return df
    
    def _add_trend_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add trend indicators (slope of rolling windows)"""
        
        key_metrics = [
            'completion_rate',
            'focus_minutes',
            'energy_level',
            'stress_level',
            'overload_index'
        ]
        
        for metric in key_metrics:
            df[f'{metric}_trend_{self.trend_window}d'] = df.groupby('user_id')[metric].transform(
                lambda x: self._calculate_trend(x, self.trend_window)
            )
        
        return df
    
    @staticmethod
    def _calculate_trend(series: pd.Series, window: int) -> pd.Series:
        """Calculate linear trend (slope) over rolling window"""
        
        def slope(y):
            if len(y) < 2:
                return 0
            x = np.arange(len(y))
            # Simple linear regression slope
            return np.polyfit(x, y, 1)[0] if len(y) > 1 else 0
        
        return series.rolling(window=window, min_periods=max(2, window//2)).apply(slope, raw=True)
    
    @staticmethod
    def _calculate_streak(df: pd.DataFrame, group_col: str, metric_col: str, threshold: float) -> pd.Series:
        """Calculate consecutive days above threshold"""
        
        def streak_counter(series):
            above_threshold = (series >= threshold).astype(int)
            streak = above_threshold * (above_threshold.groupby(
                (above_threshold != above_threshold.shift()).cumsum()
            ).cumcount() + 1)
            return streak
        
        return df.groupby(group_col)[metric_col].transform(streak_counter)
    
    def engineer_targets(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Engineer target variables for modeling
        
        Targets:
        1. Productivity Score (regression)
        2. Burnout Risk (classification: low/medium/high)
        3. Performance Drop (binary: drop in next 7 days)
        """
        
        print("\nEngineering target variables...")
        
        df = df.copy()
        
        # 1. PRODUCTIVITY SCORE (Regression Target)
        print("  → Computing productivity score...")
        df = self._compute_productivity_score(df)
        
        # 2. BURNOUT RISK (Classification Target)
        print("  → Computing burnout risk...")
        df = self._compute_burnout_risk(df)
        
        # 3. PERFORMANCE DROP PREDICTION (Binary Target)
        print("  → Computing performance drop target...")
        df = self._compute_performance_drop(df)
        
        print("✓ Target engineering complete")
        
        return df
    
    def _compute_productivity_score(self, df: pd.DataFrame) -> pd.DataFrame:
        """Compute productivity score as weighted combination of metrics"""
        
        weights = TARGET_CONFIG['productivity_weights']
        
        # Normalize components to 0-1 scale
        df['focus_minutes_norm'] = df['focus_minutes'] / df['focus_minutes'].max()
        df['context_switches_norm'] = df['context_switches'] / df['context_switches'].max()
        df['energy_level_norm'] = df['energy_level'] / 5
        
        # Compute weighted score
        df['productivity_score'] = (
            weights['completion_rate'] * df['completion_rate'] +
            weights['focus_minutes_norm'] * df['focus_minutes_norm'] +
            weights['context_switches_norm'] * df['context_switches_norm'] +  # Already negative weight
            weights['energy_level_norm'] * df['energy_level_norm']
        )
        
        # Clip to valid range
        df['productivity_score'] = df['productivity_score'].clip(0, 1)
        
        return df
    
    def _compute_burnout_risk(self, df: pd.DataFrame) -> pd.DataFrame:
        """Compute burnout risk based on multiple indicators"""
        
        thresholds = TARGET_CONFIG['burnout_thresholds']
        
        # Burnout indicators (binary flags)
        df['burnout_flag_productivity'] = (
            df['completion_rate_trend_7d'] < thresholds['productivity_trend_7d']
        ).astype(int)
        
        df['burnout_flag_stress'] = (
            df['stress_level_mean_7d'] > (3 + thresholds['stress_increase_7d'])
        ).astype(int)
        
        df['burnout_flag_sleep'] = (
            df.get('sleep_deficit', 0) < thresholds['sleep_deficit_7d']
        ).astype(int)
        
        df['burnout_flag_focus'] = (
            df['focus_minutes_trend_7d'] < thresholds['focus_drop_7d'] * df['focus_minutes'].max()
        ).astype(int)
        
        # Count active burnout flags
        df['burnout_flag_count'] = (
            df['burnout_flag_productivity'] +
            df['burnout_flag_stress'] +
            df['burnout_flag_sleep'] +
            df['burnout_flag_focus']
        )
        
        # Classify risk level
        df['burnout_risk'] = pd.cut(
            df['burnout_flag_count'],
            bins=[-1, 0, 1, 4],
            labels=['low', 'medium', 'high']
        )
        
        # Numeric encoding
        df['burnout_risk_encoded'] = df['burnout_risk'].map({
            'low': 0, 'medium': 1, 'high': 2
        })
        
        return df
    
    def _compute_performance_drop(self, df: pd.DataFrame) -> pd.DataFrame:
        """Compute whether performance drops in next N days"""
        
        threshold = TARGET_CONFIG['performance_drop_threshold']
        horizon = TARGET_CONFIG['performance_drop_horizon']
        
        # Future productivity (shifted backwards)
        df['productivity_score_future'] = df.groupby('user_id')['productivity_score'].shift(-horizon)
        
        # Performance drop flag
        df['performance_drop_next_7d'] = (
            (df['productivity_score'] - df['productivity_score_future']) > threshold
        ).astype(int)
        
        return df
    
    def prepare_modeling_dataset(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Final preparation for modeling:
        - Remove rows with insufficient history
        - Handle missing values
        - Select relevant features
        """
        
        print("\nPreparing modeling dataset...")
        
        # Remove rows with insufficient history
        df = df[df['days_since_start'] >= self.min_observations].copy()
        
        # Remove rows with missing future target (last N days)
        df = df[df['productivity_score_future'].notna()].copy()
        
        print(f"  → Rows after filtering: {len(df)}")
        print(f"  → Date range: {df['date'].min()} to {df['date'].max()}")
        
        # Check missing values
        missing_pct = (df.isnull().sum() / len(df) * 100).sort_values(ascending=False)
        missing_cols = missing_pct[missing_pct > 0]
        
        if len(missing_cols) > 0:
            print(f"\n  ⚠ Columns with missing values:")
            print(missing_cols.head(10))
        
        print("✓ Modeling dataset ready")
        
        return df


def main():
    """Load raw data, engineer features, and save processed data"""
    
    # Load raw data
    input_path = RAW_DATA_DIR / "behavioral_data_synthetic.csv"
    
    if not input_path.exists():
        print(f"Error: {input_path} not found. Run data generation first.")
        return
    
    print(f"Loading data from {input_path}...")
    df = pd.read_csv(input_path, parse_dates=['date'])
    
    print(f"Loaded {len(df)} rows, {len(df.columns)} columns")
    
    # Initialize feature engineer
    engineer = BehavioralFeatureEngineer()
    
    # Engineer features
    df = engineer.engineer_all_features(df)
    
    # Engineer targets
    df = engineer.engineer_targets(df)
    
    # Prepare for modeling
    df = engineer.prepare_modeling_dataset(df)
    
    # Save processed data
    output_path = PROCESSED_DATA_DIR / "behavioral_data_featured.csv"
    df.to_csv(output_path, index=False)
    
    print(f"\n✓ Processed data saved to: {output_path}")
    print(f"\nFinal dataset shape: {df.shape}")
    print(f"\nSample of engineered features:")
    print(df.head())
    
    # Feature summary
    print(f"\n{'='*60}")
    print("FEATURE SUMMARY")
    print(f"{'='*60}")
    print(f"Total features: {len(df.columns)}")
    print(f"\nTarget variables:")
    print(f"  - productivity_score (regression)")
    print(f"  - burnout_risk (classification)")
    print(f"  - performance_drop_next_7d (binary)")
    
    print(f"\nBurnout risk distribution:")
    print(df['burnout_risk'].value_counts(normalize=True))
    
    print(f"\nPerformance drop distribution:")
    print(df['performance_drop_next_7d'].value_counts(normalize=True))


if __name__ == "__main__":
    main()
