"""
AI Insight Generation System
Uses LLMs to translate model outputs into human-readable insights
CRITICAL: LLMs do NOT predict - they only explain existing predictions
"""

import json
from typing import Dict, List, Optional
import sys
from pathlib import Path

# Add config to path
sys.path.append(str(Path(__file__).parent.parent.parent))
from config.config import INSIGHT_CONFIG


class InsightPromptBuilder:
    """Build structured prompts for insight generation"""
    
    @staticmethod
    def build_system_prompt() -> str:
        """System prompt with strict constraints"""
        
        return """You are an analytical assistant that explains machine learning model outputs for behavioral productivity analysis.

CRITICAL CONSTRAINTS:
- You must ONLY use information provided in the input data
- Do NOT speculate, assume, or add causes not present in the data
- Do NOT provide medical advice or mental health diagnoses
- Do NOT use motivational language or emotional coaching
- Do NOT make promises about future outcomes
- If information is missing, state that clearly

Your role is to:
1. Explain predictions in plain language
2. Identify contributing behavioral factors from the data
3. Compare model results to baselines when provided
4. Suggest data-supported behavioral adjustments (not personal advice)

Your tone must be professional, calm, evidence-based, and factual."""
    
    @staticmethod
    def build_productivity_prompt(
        user_id: str,
        date: str,
        prediction: float,
        actual: Optional[float],
        top_factors: List[Dict],
        baseline_comparison: Optional[Dict] = None,
        recent_trends: Optional[Dict] = None
    ) -> str:
        """Build prompt for productivity score insight"""
        
        data = {
            "prediction_type": "productivity_score",
            "user_id": user_id,
            "date": date,
            "predicted_score": round(prediction, 3),
            "actual_score": round(actual, 3) if actual is not None else None,
            "top_contributing_factors": top_factors,
            "baseline_comparison": baseline_comparison,
            "recent_trends": recent_trends
        }
        
        prompt = f"""Given the following productivity prediction model output:

{json.dumps(data, indent=2)}

Provide a clear explanation following this structure:

**Summary**
[One sentence explaining the prediction]

**Key Drivers**
[List the top 3 factors that most influenced this prediction, with their impact values]

**Model Performance**
[If baseline comparison is available, compare model prediction to baseline]

**Data-Supported Observations**
[Based only on the provided factors and trends, note 1-2 patterns that stand out]

Keep explanations concise and factual. Do not speculate beyond the provided data."""
        
        return prompt
    
    @staticmethod
    def build_burnout_prompt(
        user_id: str,
        date: str,
        prediction: str,
        confidence: float,
        top_factors: List[Dict],
        baseline_comparison: Optional[Dict] = None,
        recent_trends: Optional[Dict] = None
    ) -> str:
        """Build prompt for burnout risk insight"""
        
        data = {
            "prediction_type": "burnout_risk",
            "user_id": user_id,
            "date": date,
            "predicted_risk": prediction,
            "confidence": round(confidence, 3),
            "top_contributing_factors": top_factors,
            "baseline_comparison": baseline_comparison,
            "recent_trends": recent_trends
        }
        
        prompt = f"""Given the following burnout risk prediction model output:

{json.dumps(data, indent=2)}

Provide a clear explanation following this structure:

**Summary**
[One sentence stating the predicted risk level and confidence]

**Key Risk Indicators**
[List the top factors contributing to this risk assessment]

**Model vs Baseline**
[If available, explain how the model's assessment differs from rule-based baseline]

**Pattern Recognition**
[Based only on provided trends, identify relevant behavioral patterns]

IMPORTANT: This is a risk assessment based on behavioral data, not a medical diagnosis. Do not provide health advice."""
        
        return prompt
    
    @staticmethod
    def build_performance_drop_prompt(
        user_id: str,
        date: str,
        prediction: bool,
        probability: float,
        top_factors: List[Dict],
        horizon_days: int = 7
    ) -> str:
        """Build prompt for performance drop prediction insight"""
        
        data = {
            "prediction_type": "performance_drop",
            "user_id": user_id,
            "date": date,
            "drop_predicted": prediction,
            "probability": round(probability, 3),
            "forecast_horizon": f"{horizon_days} days",
            "top_contributing_factors": top_factors
        }
        
        prompt = f"""Given the following performance drop prediction model output:

{json.dumps(data, indent=2)}

Provide a clear explanation following this structure:

**Alert Summary**
[State whether a performance drop is predicted and the probability]

**Contributing Signals**
[List the behavioral factors that led to this prediction]

**Interpretation**
[Explain what these factors suggest about upcoming performance trends]

Keep the explanation focused on observable patterns in the data."""
        
        return prompt


class InsightGenerator:
    """
    Generate human-readable insights from model predictions
    
    Note: This is a template for LLM integration
    In production, you would call an LLM API (OpenAI, Anthropic, local model)
    For now, this generates structured template-based insights
    """
    
    def __init__(self):
        self.prompt_builder = InsightPromptBuilder()
        self.config = INSIGHT_CONFIG
    
    def generate_productivity_insight(
        self,
        user_id: str,
        date: str,
        prediction: float,
        actual: Optional[float],
        top_factors: List[Dict],
        baseline_comparison: Optional[Dict] = None,
        recent_trends: Optional[Dict] = None
    ) -> str:
        """
        Generate insight for productivity score prediction
        
        Args:
            user_id: User identifier
            date: Prediction date
            prediction: Predicted productivity score
            actual: Actual score (if available)
            top_factors: List of {feature, impact} dicts
            baseline_comparison: Comparison to baseline model
            recent_trends: Recent behavioral trends
        
        Returns:
            Human-readable insight text
        """
        
        # Build prompt
        prompt = self.prompt_builder.build_productivity_prompt(
            user_id, date, prediction, actual, top_factors,
            baseline_comparison, recent_trends
        )
        
        # In production, call LLM API here
        # For now, generate template-based insight
        insight = self._generate_template_productivity_insight(
            prediction, actual, top_factors, baseline_comparison
        )
        
        return insight
    
    def generate_burnout_insight(
        self,
        user_id: str,
        date: str,
        prediction: str,
        confidence: float,
        top_factors: List[Dict],
        baseline_comparison: Optional[Dict] = None,
        recent_trends: Optional[Dict] = None
    ) -> str:
        """Generate insight for burnout risk prediction"""
        
        prompt = self.prompt_builder.build_burnout_prompt(
            user_id, date, prediction, confidence, top_factors,
            baseline_comparison, recent_trends
        )
        
        insight = self._generate_template_burnout_insight(
            prediction, confidence, top_factors, baseline_comparison
        )
        
        return insight
    
    def generate_performance_drop_insight(
        self,
        user_id: str,
        date: str,
        prediction: bool,
        probability: float,
        top_factors: List[Dict],
        horizon_days: int = 7
    ) -> str:
        """Generate insight for performance drop prediction"""
        
        prompt = self.prompt_builder.build_performance_drop_prompt(
            user_id, date, prediction, probability, top_factors, horizon_days
        )
        
        insight = self._generate_template_performance_drop_insight(
            prediction, probability, top_factors, horizon_days
        )
        
        return insight
    
    # Template-based insight generation (fallback without LLM)
    
    def _generate_template_productivity_insight(
        self,
        prediction: float,
        actual: Optional[float],
        top_factors: List[Dict],
        baseline_comparison: Optional[Dict]
    ) -> str:
        """Generate template-based productivity insight"""
        
        insight = f"""**Productivity Score Prediction**

**Summary**
The model predicts a productivity score of {prediction:.3f}"""
        
        if actual is not None:
            error = abs(prediction - actual)
            insight += f" (actual: {actual:.3f}, error: {error:.3f})"
        
        insight += ".\n\n**Key Drivers**\n"
        
        # Top factors
        for i, factor in enumerate(top_factors[:3], 1):
            feature = factor.get('feature', 'Unknown')
            impact = factor.get('impact', 0)
            direction = "increased" if impact > 0 else "decreased"
            insight += f"{i}. {feature.replace('_', ' ').title()}: {direction} prediction by {abs(impact):.3f}\n"
        
        if baseline_comparison:
            insight += f"\n**Model Performance**\n"
            insight += f"The model outperformed the baseline by {baseline_comparison.get('improvement', 'N/A')}.\n"
        
        insight += "\n**Data-Supported Observations**\n"
        insight += "The prediction is primarily driven by recent behavioral patterns captured in the feature set.\n"
        
        return insight
    
    def _generate_template_burnout_insight(
        self,
        prediction: str,
        confidence: float,
        top_factors: List[Dict],
        baseline_comparison: Optional[Dict]
    ) -> str:
        """Generate template-based burnout insight"""
        
        insight = f"""**Burnout Risk Assessment**

**Summary**
The model predicts **{prediction.upper()}** burnout risk with {confidence:.1%} confidence.

**Key Risk Indicators**
"""
        
        for i, factor in enumerate(top_factors[:3], 1):
            feature = factor.get('feature', 'Unknown')
            impact = factor.get('impact', 0)
            insight += f"{i}. {feature.replace('_', ' ').title()}: impact score {abs(impact):.3f}\n"
        
        if baseline_comparison:
            insight += f"\n**Model vs Baseline**\n"
            baseline_risk = baseline_comparison.get('baseline_risk', 'unknown')
            insight += f"Rule-based baseline predicted: {baseline_risk}\n"
            insight += f"Model improvement: {baseline_comparison.get('improvement', 'N/A')}\n"
        
        insight += "\n**Pattern Recognition**\n"
        if prediction == "high":
            insight += "Multiple behavioral indicators suggest elevated stress and reduced recovery patterns.\n"
        elif prediction == "medium":
            insight += "Some risk factors are present but not consistently elevated.\n"
        else:
            insight += "Behavioral patterns indicate stable work-recovery balance.\n"
        
        insight += "\n*Note: This is a risk assessment based on behavioral data, not a medical diagnosis.*\n"
        
        return insight
    
    def _generate_template_performance_drop_insight(
        self,
        prediction: bool,
        probability: float,
        top_factors: List[Dict],
        horizon_days: int
    ) -> str:
        """Generate template-based performance drop insight"""
        
        status = "IS PREDICTED" if prediction else "is not predicted"
        
        insight = f"""**Performance Drop Forecast**

**Alert Summary**
A performance drop {status} within the next {horizon_days} days (probability: {probability:.1%}).

**Contributing Signals**
"""
        
        for i, factor in enumerate(top_factors[:3], 1):
            feature = factor.get('feature', 'Unknown')
            impact = factor.get('impact', 0)
            insight += f"{i}. {feature.replace('_', ' ').title()}: impact {abs(impact):.3f}\n"
        
        insight += "\n**Interpretation**\n"
        if prediction:
            insight += f"Current behavioral patterns suggest declining performance trends. "
            insight += "The model identified signals consistent with past performance drops.\n"
        else:
            insight += f"Current patterns do not indicate imminent performance degradation. "
            insight += "Behavioral metrics remain within stable ranges.\n"
        
        return insight
    
    def format_factors(
        self,
        feature_names: List[str],
        feature_values: List[float],
        top_n: int = 5
    ) -> List[Dict]:
        """
        Format feature importance/SHAP values for insight generation
        
        Args:
            feature_names: List of feature names
            feature_values: Corresponding importance/SHAP values
            top_n: Number of top features to return
        
        Returns:
            List of {feature, impact} dictionaries
        """
        
        # Sort by absolute value
        indices = np.argsort(np.abs(feature_values))[::-1][:top_n]
        
        factors = []
        for idx in indices:
            if abs(feature_values[idx]) >= self.config['min_impact_threshold']:
                factors.append({
                    'feature': feature_names[idx],
                    'impact': float(feature_values[idx])
                })
        
        return factors


# Import numpy for formatting
import numpy as np
