"""
train_models.py  –  Real Kaggle E-Commerce Churn Dataset
Trains Logistic Regression, Random Forest, XGBoost.
Tunes the best model with RandomizedSearchCV.
"""

import os, joblib, warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, StratifiedKFold, RandomizedSearchCV
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, f1_score, roc_auc_score,
    classification_report, confusion_matrix, roc_curve,
    precision_recall_curve, average_precision_score
)
import xgboost as xgb

warnings.filterwarnings("ignore")
SEED = 42
FIG  = "reports/figures"
MDL  = "models"
os.makedirs(FIG, exist_ok=True)
os.makedirs(MDL, exist_ok=True)

# ── helpers ────────────────────────────────────────────────────────────────────
def evaluate(name, model, X_test, y_test):
    y_pred  = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]
    acc = accuracy_score(y_test, y_pred)
    f1  = f1_score(y_test, y_pred, average="binary")
    auc = roc_auc_score(y_test, y_proba)
    print(f"\n{'─'*52}")
    print(f"  {name}")
    print(f"  Accuracy : {acc:.4f} | F1 : {f1:.4f} | ROC-AUC : {auc:.4f}")
    print(f"{'─'*52}")
    print(classification_report(y_test, y_pred, target_names=["Retained","Churned"]))
    return {"model": name, "accuracy": acc, "f1": f1, "roc_auc": auc,
            "y_pred": y_pred, "y_proba": y_proba}

def plot_cm(y_test, y_pred, title, path):
    cm = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["Retained","Churned"],
                yticklabels=["Retained","Churned"], ax=ax)
    ax.set_ylabel("Actual"); ax.set_xlabel("Predicted")
    ax.set_title(title)
    plt.tight_layout(); plt.savefig(path, dpi=150); plt.close()

def plot_roc(results, y_test, path):
    fig, ax = plt.subplots(figsize=(8, 6))
    colors = ["#4C72B0","#DD8452","#55A868","#C44E52"]
    for res, c in zip(results, colors):
        fpr, tpr, _ = roc_curve(y_test, res["y_proba"])
        ax.plot(fpr, tpr, lw=2, color=c,
                label=f"{res['model']}  (AUC={res['roc_auc']:.3f})")
    ax.plot([0,1],[0,1],"k--", lw=1)
    ax.set_xlabel("False Positive Rate"); ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curves — All Models")
    ax.legend(loc="lower right")
    plt.tight_layout(); plt.savefig(path, dpi=150); plt.close()

def plot_pr(results, y_test, path):
    fig, ax = plt.subplots(figsize=(8, 6))
    colors = ["#4C72B0","#DD8452","#55A868","#C44E52"]
    for res, c in zip(results, colors):
        prec, rec, _ = precision_recall_curve(y_test, res["y_proba"])
        ap = average_precision_score(y_test, res["y_proba"])
        ax.plot(rec, prec, lw=2, color=c,
                label=f"{res['model']}  (AP={ap:.3f})")
    ax.set_xlabel("Recall"); ax.set_ylabel("Precision")
    ax.set_title("Precision-Recall Curves — All Models")
    ax.legend(loc="upper right")
    plt.tight_layout(); plt.savefig(path, dpi=150); plt.close()

def plot_feat_imp(model, feature_names, path, top_n=20):
    imp = pd.Series(model.feature_importances_, index=feature_names).nlargest(top_n).sort_values()
    fig, ax = plt.subplots(figsize=(9, 7))
    imp.plot(kind="barh", ax=ax, color="#4C72B0", edgecolor="white")
    ax.set_title(f"Top {top_n} Feature Importances"); ax.set_xlabel("Importance")
    plt.tight_layout(); plt.savefig(path, dpi=150); plt.close()

def plot_metrics(results, path):
    rows = [{k:v for k,v in r.items() if k in ("model","accuracy","f1","roc_auc")} for r in results]
    dfm  = pd.DataFrame(rows).melt(id_vars="model", var_name="Metric", value_name="Score")
    fig, ax = plt.subplots(figsize=(10, 5))
    sns.barplot(data=dfm, x="model", y="Score", hue="Metric", ax=ax, palette="muted")
    ax.set_ylim(0.4, 1.0); ax.set_title("Model Comparison: Accuracy / F1 / ROC-AUC")
    ax.set_xlabel(""); ax.legend(loc="lower right")
    ax.set_xticklabels(ax.get_xticklabels(), rotation=15, ha="right")
    plt.tight_layout(); plt.savefig(path, dpi=150); plt.close()

# ── main ───────────────────────────────────────────────────────────────────────
def main():
    print("=" * 55)
    print("  E-COMMERCE CHURN — MODEL TRAINING (Kaggle Data)")
    print("=" * 55)

    df = pd.read_csv("data/processed/churn_processed.csv")
    X  = df.drop(columns=["Churn"])
    y  = df["Churn"]
    print(f"\nFeatures: {X.shape[1]} | Samples: {len(y)} | Churn: {y.mean():.1%}")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=SEED, stratify=y
    )
    print(f"Train: {len(X_train)} | Test: {len(X_test)}")

    results = []

    # 1. Logistic Regression ───────────────────────────────────────────────────
    print("\n[1/3] Logistic Regression (baseline)…")
    lr = LogisticRegression(max_iter=1000, random_state=SEED, class_weight="balanced", C=0.1)
    lr.fit(X_train, y_train)
    r_lr = evaluate("Logistic Regression", lr, X_test, y_test)
    results.append(r_lr)
    joblib.dump(lr, f"{MDL}/logistic_regression.pkl")
    plot_cm(y_test, r_lr["y_pred"], "LR — Confusion Matrix", f"{FIG}/cm_lr.png")

    # 2. Random Forest ─────────────────────────────────────────────────────────
    print("\n[2/3] Random Forest…")
    rf = RandomForestClassifier(n_estimators=300, max_depth=10, min_samples_split=5,
                                 class_weight="balanced", random_state=SEED, n_jobs=-1)
    rf.fit(X_train, y_train)
    r_rf = evaluate("Random Forest", rf, X_test, y_test)
    results.append(r_rf)
    joblib.dump(rf, f"{MDL}/random_forest.pkl")
    plot_cm(y_test, r_rf["y_pred"], "RF — Confusion Matrix", f"{FIG}/cm_rf.png")

    # 3. XGBoost ───────────────────────────────────────────────────────────────
    print("\n[3/3] XGBoost…")
    spw = (y_train == 0).sum() / (y_train == 1).sum()
    xgb_m = xgb.XGBClassifier(n_estimators=400, learning_rate=0.05, max_depth=6,
                                subsample=0.8, colsample_bytree=0.8,
                                scale_pos_weight=spw, eval_metric="logloss",
                                random_state=SEED, n_jobs=-1)
    xgb_m.fit(X_train, y_train, eval_set=[(X_test, y_test)], verbose=False)
    r_xgb = evaluate("XGBoost", xgb_m, X_test, y_test)
    results.append(r_xgb)
    joblib.dump(xgb_m, f"{MDL}/xgboost.pkl")
    plot_cm(y_test, r_xgb["y_pred"], "XGBoost — Confusion Matrix", f"{FIG}/cm_xgb.png")

    # Tuning ───────────────────────────────────────────────────────────────────
    best_idx  = max(range(len(results)), key=lambda i: results[i]["roc_auc"])
    best_name = results[best_idx]["model"]
    print(f"\n{'='*55}")
    print(f"  Best pre-tuning: {best_name}  (AUC={results[best_idx]['roc_auc']:.4f})")
    print("  Running RandomizedSearchCV (20 iter, 5-fold)…")

    if "XGBoost" in best_name:
        param_dist = {
            "n_estimators":    [300, 400, 500],
            "learning_rate":   [0.01, 0.05, 0.1],
            "max_depth":       [4, 6, 8],
            "subsample":       [0.7, 0.8, 0.9],
            "colsample_bytree":[0.7, 0.8, 1.0],
            "min_child_weight":[1, 3, 5],
        }
        base = xgb.XGBClassifier(scale_pos_weight=spw, eval_metric="logloss",
                                  random_state=SEED, n_jobs=-1)
    else:
        param_dist = {
            "n_estimators":    [200, 300, 400],
            "max_depth":       [5, 8, 10, None],
            "min_samples_leaf":[1, 2, 5],
            "max_features":    ["sqrt", "log2"],
        }
        base = RandomForestClassifier(class_weight="balanced", random_state=SEED, n_jobs=-1)

    cv     = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    search = RandomizedSearchCV(base, param_dist, n_iter=20, cv=cv,
                                scoring="roc_auc", random_state=SEED, n_jobs=-1)
    search.fit(X_train, y_train)
    tuned  = search.best_estimator_
    print(f"  Best params: {search.best_params_}")
    r_tuned = evaluate(f"{best_name} (Tuned)", tuned, X_test, y_test)
    joblib.dump(tuned, f"{MDL}/best_model_tuned.pkl")
    plot_cm(y_test, r_tuned["y_pred"], f"{best_name} Tuned — Confusion Matrix", f"{FIG}/cm_tuned.png")

    all_results = results + [r_tuned]
    plot_roc(all_results, y_test, f"{FIG}/roc_curves.png")
    plot_pr(all_results,  y_test, f"{FIG}/pr_curves.png")
    plot_metrics(all_results, f"{FIG}/metrics_comparison.png")
    plot_feat_imp(tuned, X.columns.tolist(), f"{FIG}/feature_importance.png")

    summary = pd.DataFrame([{k:v for k,v in r.items()
                              if k in ("model","accuracy","f1","roc_auc")}
                             for r in all_results])
    summary.to_csv("reports/model_summary.csv", index=False)
    print(f"\n{'='*55}")
    print("  FINAL RESULTS")
    print("=" * 55)
    print(summary.to_string(index=False))
    print("\n✓ All artefacts saved.")

if __name__ == "__main__":
    main()
