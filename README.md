# 🔷 Behavioral Intelligence Engine (BIE)

**A research-grade data science system for modeling, predicting, and explaining human productivity patterns.**

---

## 🎯 What This Is

The Behavioral Intelligence Engine is **not** a productivity app, task manager, or note-taking system.

It is a **data science system** that:
- Analyzes time-series behavioral data
- Identifies productivity and burnout patterns  
- Predicts performance changes
- Generates grounded, human-readable insights from model outputs

**Core Philosophy**: If it doesn't produce data, improve a model, or generate insight — it doesn't belong.

---

## 🧬 Technical Approach

### Prediction Targets
1. **Productivity Score** (Regression) — Continuous performance metric
2. **Burnout Risk** (Classification) — Low/Medium/High risk levels
3. **Performance Drop** (Time-Series) — 7-day ahead forecasting

### Modeling Strategy
- **Baselines First**: Rolling averages, rule-based thresholds
- **Interpretable Models**: Linear regression, logistic regression, tree-based methods
- **Production Models**: XGBoost/LightGBM with SHAP explainability
- **Time-Aware Validation**: No random splits, walk-forward evaluation

### AI Integration
- **LLMs explain, never predict**: Structured JSON inputs only
- **Guardrails**: No speculation, medical advice, or motivational fluff
- **Grounded outputs**: Insights derived strictly from model outputs

---

## 📁 Project Structure

```
bie/
├── data/
│   ├── raw/              # Synthetic behavioral datasets
│   └── processed/        # Feature-engineered modeling data
├── notebooks/
│   ├── 01_data_generation.ipynb
│   ├── 02_feature_engineering.ipynb
│   ├── 03_modeling.ipynb
│   └── 04_explainability.ipynb
├── src/
│   ├── data/             # Data generation & processing
│   ├── features/         # Feature engineering
│   ├── models/           # Model training & evaluation
│   └── insights/         # AI insight generation
├── models/
│   └── trained/          # Serialized model artifacts
├── tests/                # Unit tests
├── requirements.txt
└── README.md
```

---

## 🛠️ Tech Stack (Free & Open-Source)

- **Core**: Python 3.12, pandas, numpy
- **ML**: scikit-learn, XGBoost, LightGBM
- **Explainability**: SHAP
- **Visualization**: matplotlib, seaborn, plotly
- **Notebooks**: Jupyter
- **Optional UI**: Streamlit (local only)

---

## 🚀 Getting Started

### Installation

```bash
# Create virtual environment
python3 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### Quick Start

```bash
# 1. Generate synthetic dataset
jupyter notebook notebooks/01_data_generation.ipynb

# 2. Engineer features
jupyter notebook notebooks/02_feature_engineering.ipynb

# 3. Train models
jupyter notebook notebooks/03_modeling.ipynb

# 4. Generate insights
jupyter notebook notebooks/04_explainability.ipynb
```

---

## 📊 Key Features

### Data Foundation
- Synthetic behavioral datasets with realistic archetypes:
  - Consistent performers
  - Sprint-crash patterns  
  - Chronic overload
  - Late bloomers
- Daily granularity, 6-12 months per user

### Feature Engineering
- **Temporal**: Rolling means, volatility, trends
- **Behavioral**: Completion ratios, focus metrics
- **Cognitive Load**: Context switching, task pressure
- **Recovery**: Sleep patterns, rest deficits
- **Momentum**: Streaks, consistency metrics

### Model Evaluation
- Regression: RMSE, MAE, residual analysis
- Classification: ROC-AUC, Precision/Recall, confusion matrices
- Time-Series: Precision@K, rolling-window validation
- **All models must beat baselines**

### Explainability
- SHAP summary plots
- Feature importance rankings
- Partial dependence plots
- Error analysis by user archetype

---

## 🎓 Research & Portfolio Use

This project demonstrates:
- **Correct problem framing**: Behavioral data as time-series
- **Rigorous evaluation**: Strong baselines, defensible metrics
- **Production thinking**: Interpretability, ethical AI usage
- **Modern ML practices**: Explainability, validation discipline

**Interview-Ready Statement**:  
*"I treated productivity as a behavioral time-series problem, built strong baselines, then layered interpretable ML models with explainability to ensure insights were actionable, not opaque."*

---

## 🔒 Constraints & Principles

### Non-Negotiable
- ✅ Free-first approach (no paid APIs)
- ✅ Data science over UI polish
- ✅ Interpretability > complexity
- ✅ LLMs do NOT predict
- ✅ Time-aware validation only

### Success Criteria
- ✅ Insights feel non-obvious
- ✅ Models outperform naïve baselines
- ✅ Decisions are clearly explainable
- ✅ Code quality signals expertise

---

## 📝 License

MIT License — Free for portfolio, research, and educational use.

---

## 🤝 Contributing

This is a research/portfolio project. Contributions welcome via:
- Feature engineering suggestions
- Model improvements
- Evaluation methodology enhancements
- Documentation improvements

**No contributions that**: Add UI complexity, paid integrations, or features without data science value.

---

## 📧 Contact

Built by [Your Name] as a demonstration of end-to-end ML system design.

**Portfolio**: [Link]  
**LinkedIn**: [Link]  
**GitHub**: [Link]

---

**Last Updated**: 2025-12-16
