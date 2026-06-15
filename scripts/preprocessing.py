"""
preprocessing.py  –  Real Kaggle E-Commerce Churn Dataset
Reusable preprocessing pipeline. Call run_pipeline() or run directly:
    python scripts/preprocessing.py
"""

import os, warnings
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
import joblib

warnings.filterwarnings("ignore")

RAW_PATH       = "data/raw/E Commerce Dataset.xlsx"
PROCESSED_PATH = "data/processed/churn_processed.csv"
SCALER_PATH    = "models/scaler.pkl"

CATEGORICAL_COLS = ["PreferredLoginDevice", "PreferredPaymentMode",
                    "Gender", "PreferedOrderCat", "MaritalStatus"]

NUMERIC_COLS = ["Tenure", "CityTier", "WarehouseToHome", "HourSpendOnApp",
                "NumberOfDeviceRegistered", "SatisfactionScore",
                "NumberOfAddress", "Complain", "OrderAmountHikeFromlastYear",
                "CouponUsed", "OrderCount", "DaySinceLastOrder", "CashbackAmount"]


def load_raw(path=RAW_PATH):
    df = pd.read_excel(path, sheet_name="E Comm")
    print(f"  Loaded: {df.shape[0]} rows × {df.shape[1]} cols")
    return df


def handle_missing(df):
    df = df.copy()
    for col in NUMERIC_COLS:
        if col in df.columns and df[col].isna().any():
            median = df[col].median()
            df[col].fillna(median, inplace=True)
    for col in CATEGORICAL_COLS:
        if col in df.columns and df[col].isna().any():
            df[col].fillna(df[col].mode()[0], inplace=True)
    return df


def remove_outliers(df, threshold=3.5):
    df = df.copy()
    mask = pd.Series(True, index=df.index)
    for col in ["WarehouseToHome", "NumberOfAddress", "CashbackAmount"]:
        if col in df.columns:
            z = (df[col] - df[col].mean()) / df[col].std()
            mask &= z.abs() < threshold
    removed = (~mask).sum()
    print(f"  Outliers removed: {removed} rows ({removed/len(df):.1%})")
    return df[mask].reset_index(drop=True)


def engineer_features(df):
    df = df.copy()
    # Order rate per tenure month (avoid div/0)
    df["order_rate"]          = df["OrderCount"] / (df["Tenure"].clip(lower=1))
    # Coupon usage rate
    df["coupon_rate"]         = df["CouponUsed"] / (df["OrderCount"].clip(lower=1))
    # Cashback per order
    df["cashback_per_order"]  = df["CashbackAmount"] / (df["OrderCount"].clip(lower=1))
    # Recency bucket: 0=active(<7d), 1=at-risk(7-30d), 2=dormant(>30d)
    df["recency_bucket"]      = pd.cut(
        df["DaySinceLastOrder"].fillna(30),
        bins=[-1, 7, 30, 9999], labels=[0, 1, 2]
    ).astype(int)
    # High device count flag
    df["multi_device"]        = (df["NumberOfDeviceRegistered"] >= 4).astype(int)
    # Satisfaction tier: low / mid / high
    df["sat_tier"]            = pd.cut(
        df["SatisfactionScore"], bins=[0, 2, 3, 5], labels=[0, 1, 2]
    ).astype(int)
    return df


def encode_categoricals(df):
    # Standardise string values first
    for col in CATEGORICAL_COLS:
        if col in df.columns:
            df[col] = df[col].astype(str).str.strip().str.title()
    df = pd.get_dummies(df, columns=CATEGORICAL_COLS, drop_first=True)
    return df


def scale_numerics(df, fit=True):
    df = df.copy()
    exclude = {"Churn", "CustomerID"}
    num_cols = [c for c in df.columns
                if df[c].dtype in [np.float64, np.int64, float, int]
                and c not in exclude]
    if fit:
        scaler = StandardScaler()
        df[num_cols] = scaler.fit_transform(df[num_cols])
        os.makedirs("models", exist_ok=True)
        joblib.dump(scaler, SCALER_PATH)
    else:
        scaler = joblib.load(SCALER_PATH)
        df[num_cols] = scaler.transform(df[num_cols])
    return df


def run_pipeline(scale=True):
    print("=" * 55)
    print("  PREPROCESSING PIPELINE")
    print("=" * 55)

    print("\n── Loading data ──")
    df = load_raw()
    print(f"  Churn rate: {df['Churn'].mean():.1%}")

    print("\n── Dropping CustomerID ──")
    df.drop(columns=["CustomerID"], inplace=True)

    print("\n── Missing value imputation ──")
    nulls_before = df.isna().sum().sum()
    df = handle_missing(df)
    print(f"  Imputed {nulls_before} cells → {df.isna().sum().sum()} remaining")

    print("\n── Removing outliers ──")
    df = remove_outliers(df)

    print("\n── Engineering features ──")
    df = engineer_features(df)
    print(f"  Features after engineering: {df.shape[1]}")

    print("\n── Encoding categoricals ──")
    df = encode_categoricals(df)
    print(f"  Features after encoding: {df.shape[1]}")

    # Final safety fillna
    df.fillna(df.median(numeric_only=True), inplace=True)

    if scale:
        print("\n── Scaling numerics ──")
        df = scale_numerics(df, fit=True)

    os.makedirs("data/processed", exist_ok=True)
    df.to_csv(PROCESSED_PATH, index=False)
    print(f"\n✓ Saved → {PROCESSED_PATH}  |  shape: {df.shape}")
    return df


if __name__ == "__main__":
    run_pipeline()
