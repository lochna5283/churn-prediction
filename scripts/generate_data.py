"""
generate_data.py
Generates a realistic synthetic e-commerce customer churn dataset (5 000 rows).
Churn probability is computed from a rule-based model mimicking real business logic.
"""

import numpy as np
import pandas as pd

np.random.seed(42)
N = 5000

# ── Demographics ──────────────────────────────────────────────────────────────
tenure_months = np.random.gamma(shape=2.5, scale=12, size=N).clip(1, 72).astype(int)
age = np.random.normal(38, 12, N).clip(18, 75).astype(int)
gender = np.random.choice(["Male", "Female", "Other"], N, p=[0.48, 0.49, 0.03])

# ── Subscription ──────────────────────────────────────────────────────────────
plan = np.random.choice(["Basic", "Standard", "Premium"], N, p=[0.40, 0.40, 0.20])
plan_price = {"Basic": 9.99, "Standard": 19.99, "Premium": 39.99}
monthly_charge = np.array([plan_price[p] for p in plan]) + np.random.normal(0, 2, N)

# ── Behaviour ─────────────────────────────────────────────────────────────────
orders_last_3m     = np.random.poisson(3.5, N)
avg_order_value    = np.random.lognormal(mean=4.0, sigma=0.6, size=N).clip(10, 500)
total_spend        = tenure_months * monthly_charge + orders_last_3m * avg_order_value
login_frequency    = np.random.poisson(8, N)
support_tickets    = np.random.poisson(0.8, N)
returns_last_3m    = np.random.poisson(0.6, N)
days_since_last    = np.random.exponential(25, N).clip(0, 365).astype(int)
promo_used         = np.random.binomial(1, 0.45, N)
payment_method     = np.random.choice(
    ["Credit Card", "Debit Card", "PayPal", "UPI"], N, p=[0.35, 0.25, 0.25, 0.15]
)
device             = np.random.choice(["Mobile", "Desktop", "Tablet"], N, p=[0.55, 0.35, 0.10])

# Satisfaction score influenced by support tickets
sat_base    = np.random.normal(3.8, 0.8, N).clip(1, 5) - support_tickets * 0.3
satisfaction = sat_base.clip(1, 5).round(1)

# ── Churn logic ───────────────────────────────────────────────────────────────
churn_prob = (
      0.05
    + (orders_last_3m == 0)         * 0.25
    + (days_since_last > 60)        * 0.20
    + (support_tickets >= 3)        * 0.15
    + (satisfaction < 2.5)          * 0.20
    + (tenure_months < 3)           * 0.10
    - (tenure_months > 24)          * 0.08
    - (plan == "Premium")           * 0.06
    - (promo_used == 1)             * 0.04
    + (returns_last_3m >= 3)        * 0.10
    + (login_frequency < 2)         * 0.12
).clip(0.02, 0.95)
churn = np.random.binomial(1, churn_prob, N)

df = pd.DataFrame({
    "customer_id":           [f"CUST{str(i).zfill(5)}" for i in range(N)],
    "age":                   age,
    "gender":                gender,
    "tenure_months":         tenure_months,
    "plan":                  plan,
    "monthly_charge":        monthly_charge.round(2),
    "total_spend":           total_spend.round(2),
    "orders_last_3m":        orders_last_3m,
    "avg_order_value":       avg_order_value.round(2),
    "login_frequency":       login_frequency,
    "support_tickets":       support_tickets,
    "returns_last_3m":       returns_last_3m,
    "days_since_last_order": days_since_last,
    "satisfaction_score":    satisfaction,
    "promo_used":            promo_used,
    "payment_method":        payment_method,
    "device":                device,
    "churn":                 churn,
})

# Inject ~3 % missing values in three columns
for col in ["satisfaction_score", "avg_order_value", "login_frequency"]:
    mask = np.random.random(N) < 0.03
    df.loc[mask, col] = np.nan

out = "/home/claude/churn-prediction/data/raw/ecommerce_churn.csv"
df.to_csv(out, index=False)
print(f"Saved {df.shape[0]} rows × {df.shape[1]} cols  →  {out}")
print(f"Churn rate: {df.churn.mean():.1%}")
