# Detecting Financial Impulse Behaviour in Young Adults
**Behavioural Analytics Hackathon – Problem Statement 2**

## Overview
An end-to-end behavioural analytics system that predicts financial impulse risk in young adults (18–30) using simulated transaction data, engineered behavioural features, and an ensemble ML model.

## Outputs
| Output | Description |
|--------|-------------|
| **Impulse Risk Score (0–100)** | Continuous risk score per user |
| **Risk Label** | Low / Medium / High classification |
| **Behavioural Trigger Profile** | Top features driving the prediction |
| **Personalised Nudge** | Actionable intervention recommendation |

## Dataset
- **Type:** Synthetic (no real behavioural financial dataset available)
- **Why synthetic:** Granular per-user transaction data with behavioural labels is not publicly available
- **Generation method:** Rule-based simulation using Beta distributions for impulse tendency, Poisson transaction arrival rates, and temporal modifiers (end-of-month surge, late-night patterns, weekend spikes)
- **Records:** 5,000 users | 634,080 transactions | 30-day simulation window
- **Features:** 15 engineered behavioural features per user

## Feature Engineering
| Feature | Behavioural Meaning |
|---------|---------------------|
| `spend_to_income_ratio` | Core solvency indicator |
| `impulse_category_ratio` | Proportion of spend in impulsive categories |
| `eom_surge_ratio` | End-of-month binge factor |
| `late_night_spend_ratio` | Late-night vulnerability |
| `burst_ratio` | Spending spike detection |
| `spend_coefficient_variation` | Spending erraticism |
| `weekend_spend_spike` | Leisure-triggered impulse |

## Model
- **Random Forest** (200 trees, balanced class weights)
- **Gradient Boosting** (150 estimators, LR=0.08)
- **Soft Voting Ensemble** (final model)

## Performance
| Metric | Score |
|--------|-------|
| AUC (OvR) | **96.3%** |
| Weighted F1 | **90.5%** |
| Accuracy | 90.5% |
| CV F1 (5-fold) | 91.2% ± 0.6% |

## Repository Structure
```
├── generate_data.py          # Synthetic data generator
├── train_model.py            # ML training, evaluation, visualizations
├── user_features.csv         # User-level feature dataset (5000 rows)
├── transactions_raw.csv      # Raw transaction logs (634K rows)
├── sample_predictions.csv    # Sample model output with nudges
├── model_metrics.csv         # Model performance summary
├── fig1_distribution.png     # Risk label distribution
├── fig2_feature_importance.png
├── fig3_confusion_matrix.png
├── fig4_score_distribution.png
├── fig5_heatmap.png
├── fig6_roc_curves.png
└── README.md
```

## How to Run
```bash
# Install dependencies
pip install pandas numpy scikit-learn matplotlib seaborn

# Step 1: Generate synthetic data
python generate_data.py

# Step 2: Train model and generate outputs
python train_model.py
```

## Nudge Examples
- **High Risk:** "You're spending over 80% of income — set a monthly budget cap."
- **Medium Risk:** "Try the 24-hour rule before non-essential purchases."
- **Low Risk:** "Great habits! Consider micro-investing your savings."
