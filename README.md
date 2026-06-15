# 🛒 E-Commerce Customer Churn Prediction

> **Week 4 Capstone Project** — End-to-End Machine Learning Pipeline  
> *Data Analytics & Machine Learning Internship Programme*  
> **Dataset:** [Kaggle — E-Commerce Customer Churn Analysis (ankitverma2010)](https://www.kaggle.com/datasets/ankitverma2010/ecommerce-customer-churn-analysis-and-prediction)

---

## 📋 Table of Contents
1. [Problem Statement](#problem-statement)
2. [Dataset](#dataset)
3. [Methodology](#methodology)
4. [Results](#results)
5. [Project Structure](#project-structure)
6. [How to Run](#how-to-run)
7. [Key Findings](#key-findings)
8. [Technologies Used](#technologies-used)
9. [Lessons Learned](#lessons-learned)

---

## Problem Statement

Customer churn — when a customer stops purchasing — is one of the costliest challenges in e-commerce. Retaining an existing customer costs **5–7× less** than acquiring a new one. Early identification of at-risk customers enables the business to act proactively with targeted retention campaigns.

**Goal:** Build a binary classifier that predicts whether a customer will churn (1) or be retained (0), providing a ranked list of at-risk customers the marketing team can act on.

**Success Metrics:**
| Metric | Rationale |
|--------|-----------|
| **ROC-AUC** | Measures discrimination ability across all decision thresholds |
| **F1-Score** | Balances precision and recall on the imbalanced minority class |
| **Precision-Recall AUC** | More informative than ROC for imbalanced datasets |

---

## Dataset

| Property | Detail |
|----------|--------|
| **Source** | Kaggle — ankitverma2010 |
| **File** | `E Commerce Dataset.xlsx` (sheet: `E Comm`) |
| **Rows** | 5 630 customers |
| **Raw Features** | 19 features + 1 target |
| **Final Features** | 35 (after engineering & encoding) |
| **Target** | `Churn` (0 = retained, 1 = churned) |
| **Churn Rate** | 16.8% (class imbalance handled via `scale_pos_weight`) |

**Feature Groups:**

| Category | Features |
|----------|----------|
| Demographics | Tenure, Gender, MaritalStatus, CityTier |
| Engagement | HourSpendOnApp, NumberOfDeviceRegistered, DaySinceLastOrder, OrderCount |
| Spend | CashbackAmount, OrderAmountHikeFromlastYear, CouponUsed |
| Satisfaction | SatisfactionScore, Complain |
| Logistics | WarehouseToHome, NumberOfAddress, PreferredLoginDevice, PreferredPaymentMode |

---

## Methodology

### Day 1 — Scoping & EDA
- Confirmed binary classification problem with 16.8% churn rate
- Full EDA: distributions, missing value heatmap, churn rate by every categorical
- **Key insight:** `Tenure`, `Complain`, `DaySinceLastOrder`, and `CashbackAmount` strongly predict churn

### Day 2 — Preprocessing
- **Missing values:** 7 columns with ~4–5% nulls → median imputation for numerics
- **Outlier removal:** Z-score threshold 3.5 on `WarehouseToHome`, `NumberOfAddress`, `CashbackAmount` → removed 261 rows (4.6%)
- **Feature engineering:** 6 derived features
  | Feature | Formula | Business Logic |
  |---------|---------|---------------|
  | `order_rate` | orders / tenure | Purchase velocity per month |
  | `coupon_rate` | coupons / orders | Promotion dependency |
  | `cashback_per_order` | cashback / orders | Retention incentive intensity |
  | `recency_bucket` | DaySinceLastOrder binned | Active / At-risk / Dormant |
  | `multi_device` | devices ≥ 4 → flag | Platform engagement |
  | `sat_tier` | SatisfactionScore binned | Low / Mid / High satisfaction |
- **Encoding:** One-hot encoding for all 5 nominal categoricals (drop-first)
- **Scaling:** StandardScaler on all numeric features

### Day 3 — Modelling
Three models trained with **stratified 80/20 train-test split:**
- Logistic Regression — linear baseline with `class_weight="balanced"`
- Random Forest — 300 trees, depth 10, balanced weights
- XGBoost — 400 trees, `scale_pos_weight=4.95` for imbalance

### Day 4 — Tuning & Evaluation
- **Method:** RandomizedSearchCV, 5-fold StratifiedKFold, 20 iterations, scoring=ROC-AUC
- **Best model:** XGBoost (highest pre-tuning AUC = 0.9939)
- **Tuned parameters:** `learning_rate=0.1`, `n_estimators=300`, `max_depth=6`, `subsample=0.8`, `colsample_bytree=0.8`
- **Threshold optimisation:** Scanned thresholds 0.1–0.9, found optimal F1 threshold

### Day 5 — Documentation
- Refactored all logic into modular scripts
- Executed all 3 notebooks end-to-end with real outputs
- Wrote this README and prepared the 10-minute presentation

---

## Results

| Model | Accuracy | F1-Score | ROC-AUC |
|-------|----------|----------|---------|
| Logistic Regression | 0.8212 | 0.6113 | 0.9181 |
| Random Forest | 0.9479 | 0.8418 | 0.9780 |
| XGBoost | 0.9832 | 0.9480 | 0.9939 |
| **XGBoost (Tuned)** ✅ | **0.9851** | **0.9529** | **0.9960** |

### Tuned XGBoost — Full Classification Report

```
              precision    recall  f1-score   support

    Retained       0.99      0.99      0.99       902
     Churned       0.96      0.94      0.95       172

    accuracy                           0.99      1074
   macro avg       0.98      0.97      0.97      1074
weighted avg       0.99      0.99      0.99      1074
```

### Top 5 Predictors

| Rank | Feature | Business Meaning |
|------|---------|-----------------|
| 1 | `Tenure` | New customers churn most — onboarding critical |
| 2 | `Complain` | Complaint filed = near-certain churn indicator |
| 3 | `DaySinceLastOrder` | Recency gap is a disengagement signal |
| 4 | `CashbackAmount` | Cashback rewards reduce churn significantly |
| 5 | `order_rate` | Declining purchase velocity precedes churn |

---

## Project Structure

```
churn-prediction/
├── data/
│   ├── raw/
│   │   └── E Commerce Dataset.xlsx     # Kaggle dataset (original)
│   └── processed/
│       └── churn_processed.csv         # Cleaned, engineered, scaled (5 369 × 36)
│
├── notebooks/
│   ├── 01_EDA.ipynb                    # Exploratory Data Analysis (8 sections)
│   ├── 02_Preprocessing.ipynb          # Full preprocessing walkthrough
│   └── 03_Modelling.ipynb              # Training, tuning, evaluation, insights
│
├── scripts/
│   ├── generate_data.py                # (Legacy) synthetic data generator
│   ├── preprocessing.py                # Reusable preprocessing pipeline module
│   └── train_models.py                 # Model training & evaluation runner
│
├── models/
│   ├── logistic_regression.pkl         # Baseline model
│   ├── random_forest.pkl               # Ensemble model
│   ├── xgboost.pkl                     # Pre-tuning XGBoost
│   ├── best_model_tuned.pkl            # ← Production-ready model
│   └── scaler.pkl                      # Fitted StandardScaler
│
├── reports/
│   ├── model_summary.csv               # Results table
│   └── figures/
│       ├── eda_target_dist.png
│       ├── eda_distributions.png
│       ├── eda_categoricals.png
│       ├── eda_correlation.png
│       ├── eda_tenure_satisfaction.png
│       ├── preprocessing_outliers_before.png
│       ├── preprocessing_engineered.png
│       ├── roc_curves.png
│       ├── pr_curves.png
│       ├── metrics_comparison.png
│       ├── feature_importance.png
│       ├── cm_best.png
│       └── threshold_optimisation.png
│
├── requirements.txt
└── README.md
```

---

## How to Run

### Prerequisites
- Python 3.10+
- Kaggle dataset file: `E Commerce Dataset.xlsx` → place in `data/raw/`

### 1. Clone the repository
```bash
git clone https://github.com/<your-username>/churn-prediction.git
cd churn-prediction
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Run the full pipeline
```bash
# Step 1: Preprocess data
python scripts/preprocessing.py

# Step 2: Train & evaluate all models
python scripts/train_models.py
```

### 4. Explore notebooks interactively
```bash
jupyter notebook notebooks/
```
Open in order: `01_EDA.ipynb` → `02_Preprocessing.ipynb` → `03_Modelling.ipynb`

---

## Key Findings

1. **Complaints are the strongest short-term churn signal.** Customers who filed a complaint in the last period churned at ~42% vs 13% for those who did not. A dedicated complaint resolution workflow with a 24-hour response SLA would likely yield the highest retention ROI.

2. **New customers (0–3 months) are the most vulnerable.** Churn rate for month 0–3 customers is over 3× the overall average. A structured onboarding programme (welcome offers, guided product discovery) should target this cohort.

3. **Cashback works.** Higher cashback amounts correlate strongly with lower churn. The programme is cost-effective — recommend expanding it for the top 20% highest-churn-risk customers.

4. **XGBoost substantially outperforms simpler models.** Logistic Regression achieves 91.8% AUC — a strong baseline — but XGBoost reaches 99.6% AUC, indicating highly non-linear feature interactions that tree-based models capture better.

5. **Class imbalance requires deliberate handling.** Without `scale_pos_weight`, XGBoost would achieve 98% accuracy while missing most churners. Always evaluate on F1 and Precision-Recall AUC, not just accuracy.

---

## Technologies Used

| Category | Tools |
|----------|-------|
| Language | Python 3.12 |
| Data | NumPy, Pandas, Openpyxl |
| Visualisation | Matplotlib, Seaborn |
| Machine Learning | Scikit-learn, XGBoost |
| Environment | Jupyter Notebook |
| Version Control | Git & GitHub |

---

## Lessons Learned

- **Real data is messier** — the Kaggle dataset had 7 columns with missing values and categorical inconsistencies requiring careful standardisation
- **Feature engineering matters** — `order_rate` and `recency_bucket` both ranked in top-10 importances, validating the engineering step
- **ROC-AUC vs F1 tradeoff** — Logistic Regression achieved 91.8% AUC but poor F1 due to threshold placement; AUC measures potential, F1 measures real-world performance
- **Threshold tuning is free performance** — scanning the decision threshold added ~0.5% F1 without any retraining
- **Modular code pays off** — separating `preprocessing.py` from notebooks made debugging and re-running sub-steps much faster

---

*Capstone Project — Week 4 | Data Analytics & Machine Learning Internship*
