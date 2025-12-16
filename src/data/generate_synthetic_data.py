"""
Synthetic behavioral data generation
Creates realistic time-series behavioral data with different user archetypes
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from typing import Dict, List
import sys
from pathlib import Path

# Add config to path
sys.path.append(str(Path(__file__).parent.parent.parent))
from config.config import DATA_GEN_CONFIG, RANDOM_STATE, RAW_DATA_DIR


class BehavioralDataGenerator:
    """Generate synthetic behavioral data with realistic patterns"""
    
    def __init__(self, random_state: int = RANDOM_STATE):
        self.random_state = random_state
        np.random.seed(random_state)
        
    def generate_archetype(
        self, 
        user_id: str, 
        archetype: str, 
        n_days: int, 
        start_date: str
    ) -> pd.DataFrame:
        """
        Generate behavioral data for a specific user archetype
        
        Archetypes:
        - consistent_performer: Stable, predictable patterns
        - sprint_crash: High intensity followed by burnout periods
        - chronic_overload: Consistently high load, declining performance
        - late_bloomer: Starts slow, improves over time
        - weekend_warrior: High weekday load, weekend recovery
        """
        
        dates = pd.date_range(start=start_date, periods=n_days, freq='D')
        
        # Base patterns
        if archetype == "consistent_performer":
            data = self._generate_consistent(n_days)
            
        elif archetype == "sprint_crash":
            data = self._generate_sprint_crash(n_days)
            
        elif archetype == "chronic_overload":
            data = self._generate_chronic_overload(n_days)
            
        elif archetype == "late_bloomer":
            data = self._generate_late_bloomer(n_days)
            
        elif archetype == "weekend_warrior":
            data = self._generate_weekend_warrior(n_days, dates)
            
        else:
            raise ValueError(f"Unknown archetype: {archetype}")
        
        # Create DataFrame
        df = pd.DataFrame(data)
        df['user_id'] = user_id
        df['date'] = dates
        df['archetype'] = archetype
        
        # Reorder columns
        cols = ['user_id', 'date', 'archetype'] + [col for col in df.columns if col not in ['user_id', 'date', 'archetype']]
        df = df[cols]
        
        return df
    
    def _generate_consistent(self, n_days: int) -> Dict:
        """Consistent performer: stable patterns with low variance"""
        
        base_tasks = 8
        base_focus = 240  # 4 hours
        base_sleep = 7.5
        
        return {
            'tasks_planned': np.random.poisson(base_tasks, n_days),
            'tasks_completed': np.random.poisson(base_tasks * 0.85, n_days),
            'focus_minutes': np.clip(np.random.normal(base_focus, 30, n_days), 60, 480),
            'context_switches': np.random.poisson(12, n_days),
            'active_hours': np.clip(np.random.normal(8, 1, n_days), 4, 12),
            'idle_minutes': np.clip(np.random.normal(90, 20, n_days), 30, 180),
            'sleep_hours': np.clip(np.random.normal(base_sleep, 0.5, n_days), 6, 9),
            'energy_level': np.random.choice([3, 4, 5], n_days, p=[0.2, 0.5, 0.3]),
            'stress_level': np.random.choice([1, 2, 3], n_days, p=[0.3, 0.5, 0.2]),
            'mood_score': np.random.choice([3, 4, 5], n_days, p=[0.2, 0.5, 0.3]),
            'interruptions': np.random.poisson(3, n_days),
            'notes_volume': np.random.poisson(5, n_days)
        }
    
    def _generate_sprint_crash(self, n_days: int) -> Dict:
        """Sprint-crash pattern: high intensity followed by burnout"""
        
        data = {key: [] for key in [
            'tasks_planned', 'tasks_completed', 'focus_minutes', 
            'context_switches', 'active_hours', 'idle_minutes',
            'sleep_hours', 'energy_level', 'stress_level', 
            'mood_score', 'interruptions', 'notes_volume'
        ]}
        
        cycle_length = 21  # 3-week cycles
        
        for day in range(n_days):
            cycle_position = day % cycle_length
            
            if cycle_position < 14:  # Sprint phase (2 weeks)
                intensity = 1.0 + (cycle_position / 14) * 0.5  # Increasing intensity
                
                data['tasks_planned'].append(int(np.random.poisson(12 * intensity)))
                data['tasks_completed'].append(int(np.random.poisson(9 * intensity)))
                data['focus_minutes'].append(float(np.clip(np.random.normal(320 * intensity, 40), 120, 600)))
                data['context_switches'].append(int(np.random.poisson(20 * intensity)))
                data['active_hours'].append(float(np.clip(np.random.normal(10 * intensity, 1), 6, 14)))
                data['idle_minutes'].append(float(np.clip(np.random.normal(60, 15), 20, 120)))
                data['sleep_hours'].append(float(np.clip(np.random.normal(6.5 - cycle_position/30, 0.7), 5, 8)))
                data['energy_level'].append(np.random.choice([2, 3, 4], p=[0.3, 0.5, 0.2]))
                data['stress_level'].append(np.random.choice([3, 4, 5], p=[0.2, 0.5, 0.3]))
                data['mood_score'].append(np.random.choice([2, 3, 4], p=[0.3, 0.5, 0.2]))
                data['interruptions'].append(int(np.random.poisson(8)))
                data['notes_volume'].append(int(np.random.poisson(8)))
                
            else:  # Crash phase (1 week)
                recovery = (cycle_position - 14) / 7  # 0 to 1
                
                data['tasks_planned'].append(int(np.random.poisson(4)))
                data['tasks_completed'].append(int(np.random.poisson(2 + recovery * 2)))
                data['focus_minutes'].append(float(np.clip(np.random.normal(100 + recovery * 100, 30), 30, 240)))
                data['context_switches'].append(int(np.random.poisson(5)))
                data['active_hours'].append(float(np.clip(np.random.normal(4 + recovery * 2, 1), 2, 8)))
                data['idle_minutes'].append(float(np.clip(np.random.normal(150, 30), 60, 240)))
                data['sleep_hours'].append(float(np.clip(np.random.normal(8 + recovery, 0.8), 7, 10)))
                data['energy_level'].append(np.random.choice([1, 2, 3], p=[0.4, 0.4, 0.2]))
                data['stress_level'].append(np.random.choice([2, 3, 4], p=[0.5, 0.3, 0.2]))
                data['mood_score'].append(np.random.choice([2, 3, 4], p=[0.4, 0.4, 0.2]))
                data['interruptions'].append(int(np.random.poisson(2)))
                data['notes_volume'].append(int(np.random.poisson(3)))
        
        return data
    
    def _generate_chronic_overload(self, n_days: int) -> Dict:
        """Chronic overload: consistently high load, declining performance"""
        
        data = {key: [] for key in [
            'tasks_planned', 'tasks_completed', 'focus_minutes', 
            'context_switches', 'active_hours', 'idle_minutes',
            'sleep_hours', 'energy_level', 'stress_level', 
            'mood_score', 'interruptions', 'notes_volume'
        ]}
        
        for day in range(n_days):
            # Gradual decline in performance
            decline_factor = 1.0 - (day / n_days) * 0.3  # 30% decline over period
            
            data['tasks_planned'].append(int(np.random.poisson(15)))
            data['tasks_completed'].append(int(np.random.poisson(10 * decline_factor)))
            data['focus_minutes'].append(float(np.clip(np.random.normal(300 * decline_factor, 50), 100, 450)))
            data['context_switches'].append(int(np.random.poisson(25)))
            data['active_hours'].append(float(np.clip(np.random.normal(11, 1), 8, 14)))
            data['idle_minutes'].append(float(np.clip(np.random.normal(70, 20), 30, 150)))
            data['sleep_hours'].append(float(np.clip(np.random.normal(6.5 - day/n_days, 0.6), 5, 7.5)))
            
            # Declining energy, increasing stress
            energy_prob = [0.5, 0.3, 0.2] if day < n_days/2 else [0.6, 0.3, 0.1]
            data['energy_level'].append(np.random.choice([1, 2, 3], p=energy_prob))
            
            stress_prob = [0.2, 0.3, 0.5] if day < n_days/2 else [0.1, 0.3, 0.6]
            data['stress_level'].append(np.random.choice([3, 4, 5], p=stress_prob))
            
            mood_prob = [0.3, 0.4, 0.3] if day < n_days/2 else [0.5, 0.3, 0.2]
            data['mood_score'].append(np.random.choice([2, 3, 4], p=mood_prob))
            
            data['interruptions'].append(int(np.random.poisson(10)))
            data['notes_volume'].append(int(np.random.poisson(6)))
        
        return data
    
    def _generate_late_bloomer(self, n_days: int) -> Dict:
        """Late bloomer: starts slow, improves over time"""
        
        data = {key: [] for key in [
            'tasks_planned', 'tasks_completed', 'focus_minutes', 
            'context_switches', 'active_hours', 'idle_minutes',
            'sleep_hours', 'energy_level', 'stress_level', 
            'mood_score', 'interruptions', 'notes_volume'
        ]}
        
        for day in range(n_days):
            # Gradual improvement
            improvement_factor = 0.5 + (day / n_days) * 0.5  # 50% to 100%
            
            data['tasks_planned'].append(int(np.random.poisson(6 + improvement_factor * 6)))
            data['tasks_completed'].append(int(np.random.poisson(4 + improvement_factor * 6)))
            data['focus_minutes'].append(float(np.clip(np.random.normal(150 + improvement_factor * 150, 40), 60, 400)))
            data['context_switches'].append(int(np.random.poisson(20 - improvement_factor * 10)))
            data['active_hours'].append(float(np.clip(np.random.normal(6 + improvement_factor * 3, 1), 4, 10)))
            data['idle_minutes'].append(float(np.clip(np.random.normal(120 - improvement_factor * 40, 25), 40, 180)))
            data['sleep_hours'].append(float(np.clip(np.random.normal(7 + improvement_factor * 0.5, 0.6), 6.5, 8.5)))
            
            # Improving energy and mood
            energy_prob = [0.4, 0.4, 0.2] if day < n_days/2 else [0.2, 0.4, 0.4]
            data['energy_level'].append(np.random.choice([2, 3, 4], p=energy_prob))
            
            stress_prob = [0.3, 0.5, 0.2] if day < n_days/2 else [0.4, 0.5, 0.1]
            data['stress_level'].append(np.random.choice([2, 3, 4], p=stress_prob))
            
            mood_prob = [0.3, 0.4, 0.3] if day < n_days/2 else [0.2, 0.4, 0.4]
            data['mood_score'].append(np.random.choice([3, 4, 5], p=mood_prob))
            
            data['interruptions'].append(int(np.random.poisson(5)))
            data['notes_volume'].append(int(np.random.poisson(4 + improvement_factor * 3)))
        
        return data
    
    def _generate_weekend_warrior(self, n_days: int, dates: pd.DatetimeIndex) -> Dict:
        """Weekend warrior: high weekday load, weekend recovery"""
        
        data = {key: [] for key in [
            'tasks_planned', 'tasks_completed', 'focus_minutes', 
            'context_switches', 'active_hours', 'idle_minutes',
            'sleep_hours', 'energy_level', 'stress_level', 
            'mood_score', 'interruptions', 'notes_volume'
        ]}
        
        for date in dates:
            is_weekend = date.dayofweek >= 5  # Saturday = 5, Sunday = 6
            
            if is_weekend:
                # Weekend: low activity, recovery
                data['tasks_planned'].append(int(np.random.poisson(2)))
                data['tasks_completed'].append(int(np.random.poisson(1)))
                data['focus_minutes'].append(float(np.clip(np.random.normal(60, 20), 10, 120)))
                data['context_switches'].append(int(np.random.poisson(3)))
                data['active_hours'].append(float(np.clip(np.random.normal(3, 1), 1, 6)))
                data['idle_minutes'].append(float(np.clip(np.random.normal(180, 40), 100, 300)))
                data['sleep_hours'].append(float(np.clip(np.random.normal(9, 0.7), 8, 10)))
                data['energy_level'].append(np.random.choice([3, 4, 5], p=[0.2, 0.4, 0.4]))
                data['stress_level'].append(np.random.choice([1, 2], p=[0.6, 0.4]))
                data['mood_score'].append(np.random.choice([4, 5], p=[0.4, 0.6]))
                data['interruptions'].append(int(np.random.poisson(1)))
                data['notes_volume'].append(int(np.random.poisson(2)))
            else:
                # Weekday: high intensity
                data['tasks_planned'].append(int(np.random.poisson(11)))
                data['tasks_completed'].append(int(np.random.poisson(9)))
                data['focus_minutes'].append(float(np.clip(np.random.normal(300, 50), 150, 480)))
                data['context_switches'].append(int(np.random.poisson(18)))
                data['active_hours'].append(float(np.clip(np.random.normal(9, 1), 7, 12)))
                data['idle_minutes'].append(float(np.clip(np.random.normal(80, 25), 40, 150)))
                data['sleep_hours'].append(float(np.clip(np.random.normal(7, 0.6), 6, 8)))
                data['energy_level'].append(np.random.choice([2, 3, 4], p=[0.3, 0.5, 0.2]))
                data['stress_level'].append(np.random.choice([3, 4, 5], p=[0.4, 0.4, 0.2]))
                data['mood_score'].append(np.random.choice([2, 3, 4], p=[0.2, 0.5, 0.3]))
                data['interruptions'].append(int(np.random.poisson(6)))
                data['notes_volume'].append(int(np.random.poisson(7)))
        
        return data
    
    def generate_dataset(
        self, 
        n_users: int = None,
        days_per_user: int = None,
        start_date: str = None,
        archetypes: List[str] = None
    ) -> pd.DataFrame:
        """
        Generate complete synthetic dataset with multiple users
        
        Args:
            n_users: Number of users to generate
            days_per_user: Number of days per user
            start_date: Start date for data generation
            archetypes: List of archetypes to use
        
        Returns:
            DataFrame with behavioral data for all users
        """
        
        # Use config defaults if not provided
        n_users = n_users or DATA_GEN_CONFIG['n_users']
        days_per_user = days_per_user or DATA_GEN_CONFIG['days_per_user']
        start_date = start_date or DATA_GEN_CONFIG['start_date']
        archetypes = archetypes or DATA_GEN_CONFIG['archetypes']
        
        # Distribute archetypes across users
        user_archetypes = []
        for i in range(n_users):
            user_archetypes.append(archetypes[i % len(archetypes)])
        
        # Generate data for each user
        all_data = []
        
        for i, archetype in enumerate(user_archetypes):
            user_id = f"U_{i+1:03d}"
            
            print(f"Generating user {user_id} ({archetype})...")
            
            user_data = self.generate_archetype(
                user_id=user_id,
                archetype=archetype,
                n_days=days_per_user,
                start_date=start_date
            )
            
            all_data.append(user_data)
        
        # Combine all users
        full_dataset = pd.concat(all_data, ignore_index=True)
        
        # Add derived columns
        full_dataset['completion_rate'] = np.clip(
            full_dataset['tasks_completed'] / full_dataset['tasks_planned'].replace(0, 1),
            0, 1
        )
        
        print(f"\n✓ Generated {len(full_dataset)} observations for {n_users} users")
        print(f"✓ Date range: {full_dataset['date'].min()} to {full_dataset['date'].max()}")
        
        return full_dataset


def main():
    """Generate and save synthetic dataset"""
    
    generator = BehavioralDataGenerator()
    
    # Generate dataset
    df = generator.generate_dataset()
    
    # Save to CSV
    output_path = RAW_DATA_DIR / "behavioral_data_synthetic.csv"
    df.to_csv(output_path, index=False)
    
    print(f"\n✓ Dataset saved to: {output_path}")
    print(f"\n{df.head()}")
    print(f"\nDataset shape: {df.shape}")
    print(f"\nArchetype distribution:")
    print(df.groupby('archetype')['user_id'].nunique())


if __name__ == "__main__":
    main()
