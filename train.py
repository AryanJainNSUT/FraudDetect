"""
train.py — The heavy lifter. 

This script does the entire ML workflow in one shot:
  1. Loads our fake dataset
  2. Splits it up (making sure we don't accidentally put all the fraud in the test set)
  3. Scales the numbers down using our RobustScaler
  4. Balances the heavily skewed data (compares SMOTE vs Class Weights)
  5. Trains 4 different models to see which one wins
  6. Hyperparameter tunes the winner (XGBoost)
  7. Saves the best model and scaler to disk as .pkl files
  8. Spits out all those pretty graphs into the public/plots folder

Just run `python train.py` and grab a coffee.
"""

import os
import warnings

import joblib
import matplotlib
matplotlib.use("Agg")  # non-interactive backend — safe for scripts
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    classification_report,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
    average_precision_score,
)
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, train_test_split
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from utils import FEATURE_COLUMNS, apply_scaler, fit_and_save_scaler, load_data

warnings.filterwarnings("ignore")

# ── Paths ──────────────────────────────────────────────────────────────────────
DATA_PATH = "credit_card_transactions.csv"
MODEL_PATH = "model.pkl"
SCALER_PATH = "scaler.pkl"
PLOTS_DIR = os.path.join("public", "plots")
METRICS_PATH = os.path.join("public", "metrics.json")

os.makedirs(PLOTS_DIR, exist_ok=True)

RANDOM_SEED = 42


# ── 1. Load Data ───────────────────────────────────────────────────────────────
print("\n[1/7] Loading data...")
df = load_data(DATA_PATH)
print(f"  Shape        : {df.shape}")
print(f"  Fraud rate   : {df['is_fraud'].mean() * 100:.2f}%")
print(f"  Missing vals : {df.isnull().sum().sum()}")


# ── 2. EDA Plots ───────────────────────────────────────────────────────────────
print("\n[2/7] Generating EDA plots...")

palette = {"Genuine": "#4ade80", "Fraud": "#f87171"}

# 2a — Class distribution
fig, ax = plt.subplots(figsize=(6, 4))
counts = df["is_fraud"].value_counts()
ax.bar(["Genuine", "Fraud"], counts.values, color=["#4ade80", "#f87171"], edgecolor="white", width=0.5)
ax.set_title("Transaction Class Distribution", fontsize=13, fontweight="bold")
ax.set_ylabel("Count")
for i, v in enumerate(counts.values):
    ax.text(i, v + 100, f"{v:,}", ha="center", fontsize=10)
fig.tight_layout()
fig.savefig(os.path.join(PLOTS_DIR, "class_distribution.png"), dpi=120)
plt.close(fig)

# 2b — Transaction amount by class
fig, ax = plt.subplots(figsize=(8, 4))
for label, name in [(0, "Genuine"), (1, "Fraud")]:
    vals = df[df["is_fraud"] == label]["transaction_amount"].clip(upper=2000)
    ax.hist(vals, bins=60, alpha=0.65, label=name, color=palette[name], edgecolor="none")
ax.set_title("Transaction Amount Distribution", fontsize=13, fontweight="bold")
ax.set_xlabel("Amount (USD)")
ax.set_ylabel("Frequency")
ax.legend()
fig.tight_layout()
fig.savefig(os.path.join(PLOTS_DIR, "amount_distribution.png"), dpi=120)
plt.close(fig)

# 2c — Correlation heatmap
fig, ax = plt.subplots(figsize=(8, 6))
corr = df[FEATURE_COLUMNS + ["is_fraud"]].corr()
sns.heatmap(
    corr, annot=True, fmt=".2f", cmap="coolwarm", center=0,
    linewidths=0.5, ax=ax, annot_kws={"size": 8},
)
ax.set_title("Feature Correlation Heatmap", fontsize=13, fontweight="bold")
fig.tight_layout()
fig.savefig(os.path.join(PLOTS_DIR, "correlation_matrix.png"), dpi=120)
plt.close(fig)

# 2d — Distance from home by class
fig, ax = plt.subplots(figsize=(8, 4))
for label, name in [(0, "Genuine"), (1, "Fraud")]:
    vals = df[df["is_fraud"] == label]["distance_from_home"].clip(upper=400)
    ax.hist(vals, bins=50, alpha=0.65, label=name, color=palette[name], edgecolor="none")
ax.set_title("Distance from Home by Class", fontsize=13, fontweight="bold")
ax.set_xlabel("Distance (miles)")
ax.set_ylabel("Frequency")
ax.legend()
fig.tight_layout()
fig.savefig(os.path.join(PLOTS_DIR, "distance_distribution.png"), dpi=120)
plt.close(fig)

print("  EDA plots saved.")


# ── 3. Preprocessing ───────────────────────────────────────────────────────────
print("\n[3/7] Preprocessing...")

X = df[FEATURE_COLUMNS]
y = df["is_fraud"]

# Stratified split — ensures both train and test contain ~1.2% fraud
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=RANDOM_SEED, stratify=y
)

# Fit scaler on training data only, then apply to both sets
scaler = fit_and_save_scaler(X_train, SCALER_PATH)
X_train_scaled = apply_scaler(X_train, scaler)
X_test_scaled = apply_scaler(X_test, scaler)

# SMOTE — creates synthetic minority (fraud) samples in feature space.
# We apply SMOTE only to the training set. Applying it to test data would
# artificially inflate performance — a common, costly mistake.
smote = SMOTE(random_state=RANDOM_SEED)
X_train_smote, y_train_smote = smote.fit_resample(X_train_scaled, y_train)

print(f"  Train size (original) : {len(X_train_scaled):,}  |  Fraud: {y_train.sum():,}")
print(f"  Train size (SMOTE)    : {len(X_train_smote):,}  |  Fraud: {y_train_smote.sum():,}")
print(f"  Test size             : {len(X_test_scaled):,}  |  Fraud: {y_test.sum():,}")


# ── 4. Model Definitions ───────────────────────────────────────────────────────
print("\n[4/7] Training models...")

# class_weight='balanced' adjusts loss weights inversely proportional to
# class frequency. This is an alternative to SMOTE for handling imbalance
# — we use both approaches and compare results.
models = {
    "Logistic Regression": LogisticRegression(
        class_weight="balanced", max_iter=1000, random_state=RANDOM_SEED
    ),
    "Decision Tree": DecisionTreeClassifier(
        class_weight="balanced", max_depth=8, random_state=RANDOM_SEED
    ),
    "Random Forest": RandomForestClassifier(
        class_weight="balanced", n_estimators=150, max_depth=12,
        random_state=RANDOM_SEED, n_jobs=-1
    ),
    "XGBoost": XGBClassifier(
        scale_pos_weight=y_train.value_counts()[0] / y_train.value_counts()[1],
        n_estimators=200, max_depth=6, learning_rate=0.05,
        random_state=RANDOM_SEED, eval_metric="aucpr", verbosity=0,
    ),
}


# ── 5. Train, Evaluate, and Collect Metrics ────────────────────────────────────
def evaluate(model, X_tr, y_tr, X_te, y_te, name: str) -> dict:
    """Train a model, compute all key metrics, and return as a dict."""
    model.fit(X_tr, y_tr)
    y_pred = model.predict(X_te)
    y_prob = model.predict_proba(X_te)[:, 1]

    report = classification_report(y_te, y_pred, output_dict=True, zero_division=0)
    roc_auc = roc_auc_score(y_te, y_prob)
    pr_auc = average_precision_score(y_te, y_prob)

    print(f"  {name:<22}  ROC-AUC: {roc_auc:.3f}  PR-AUC: {pr_auc:.3f}  "
          f"F1: {report['1']['f1-score']:.3f}")

    return {
        "name": name,
        "precision": round(report["1"]["precision"], 4),
        "recall": round(report["1"]["recall"], 4),
        "f1": round(report["1"]["f1-score"], 4),
        "roc_auc": round(roc_auc, 4),
        "pr_auc": round(pr_auc, 4),
        "y_prob": y_prob,
        "y_pred": y_pred,
        "model": model,
    }


results = {}
for name, model in models.items():
    # XGBoost uses its own scale_pos_weight — train on class-weighted scaled data
    # All others use class_weight='balanced' — train on SMOTE-balanced data
    if name == "XGBoost":
        results[name] = evaluate(model, X_train_scaled, y_train, X_test_scaled, y_test, name)
    else:
        results[name] = evaluate(model, X_train_smote, y_train_smote, X_test_scaled, y_test, name)


# ── 6. Evaluation Plots ────────────────────────────────────────────────────────
print("\n[5/7] Generating evaluation plots...")

colors = ["#6366f1", "#f59e0b", "#10b981", "#ef4444"]

# ROC Curve — all models on one plot
fig, ax = plt.subplots(figsize=(7, 5))
for (name, res), color in zip(results.items(), colors):
    fpr, tpr, _ = roc_curve(y_test, res["y_prob"])
    ax.plot(fpr, tpr, label=f"{name} (AUC={res['roc_auc']:.3f})", color=color, linewidth=2)
ax.plot([0, 1], [0, 1], "k--", linewidth=1, label="Random Baseline")
ax.set_title("ROC Curve — All Models", fontsize=13, fontweight="bold")
ax.set_xlabel("False Positive Rate")
ax.set_ylabel("True Positive Rate")
ax.legend(fontsize=9)
fig.tight_layout()
fig.savefig(os.path.join(PLOTS_DIR, "roc_curve.png"), dpi=120)
plt.close(fig)

# Precision-Recall Curve — more meaningful for imbalanced datasets
# PR-AUC removes True Negatives from the equation, so a naive "predict all
# genuine" classifier scores near 0 rather than a misleading high ROC-AUC.
fig, ax = plt.subplots(figsize=(7, 5))
for (name, res), color in zip(results.items(), colors):
    prec, rec, _ = precision_recall_curve(y_test, res["y_prob"])
    ax.plot(rec, prec, label=f"{name} (PR-AUC={res['pr_auc']:.3f})", color=color, linewidth=2)
baseline = y_test.mean()
ax.axhline(baseline, color="black", linestyle="--", linewidth=1, label=f"Baseline ({baseline:.3f})")
ax.set_title("Precision-Recall Curve — All Models", fontsize=13, fontweight="bold")
ax.set_xlabel("Recall")
ax.set_ylabel("Precision")
ax.legend(fontsize=9)
fig.tight_layout()
fig.savefig(os.path.join(PLOTS_DIR, "pr_curve.png"), dpi=120)
plt.close(fig)

# Confusion Matrices — 2x2 grid
fig, axes = plt.subplots(2, 2, figsize=(10, 8))
fig.suptitle("Confusion Matrices", fontsize=14, fontweight="bold")
for ax, (name, res) in zip(axes.flatten(), results.items()):
    disp = ConfusionMatrixDisplay.from_predictions(
        y_test, res["y_pred"], display_labels=["Genuine", "Fraud"],
        colorbar=False, ax=ax, cmap="Blues",
    )
    ax.set_title(name, fontsize=11)
fig.tight_layout()
fig.savefig(os.path.join(PLOTS_DIR, "confusion_matrices.png"), dpi=120)
plt.close(fig)

print("  Evaluation plots saved.")


# ── 7. Select Best Model and Tune ─────────────────────────────────────────────
print("\n[6/7] Hyperparameter tuning best model...")

# Select best model by PR-AUC (most informative metric for fraud detection)
best_name = max(results, key=lambda k: results[k]["pr_auc"])
print(f"  Best base model: {best_name} (PR-AUC = {results[best_name]['pr_auc']:.3f})")

# Tune XGBoost or Random Forest depending on which won
cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_SEED)

if best_name == "XGBoost":
    param_dist = {
        "n_estimators": [150, 200, 300],
        "max_depth": [4, 6, 8],
        "learning_rate": [0.03, 0.05, 0.1],
        "subsample": [0.7, 0.85, 1.0],
        "colsample_bytree": [0.7, 0.85, 1.0],
    }
    base_tuned = XGBClassifier(
        scale_pos_weight=y_train.value_counts()[0] / y_train.value_counts()[1],
        random_state=RANDOM_SEED, eval_metric="aucpr", verbosity=0,
    )
    search = RandomizedSearchCV(
        base_tuned, param_dist, n_iter=20, scoring="average_precision",
        cv=cv, random_state=RANDOM_SEED, n_jobs=-1, verbose=0,
    )
    search.fit(X_train_scaled, y_train)
else:
    param_dist = {
        "n_estimators": [100, 200, 300],
        "max_depth": [8, 12, 16, None],
        "min_samples_leaf": [1, 2, 4],
        "max_features": ["sqrt", "log2"],
    }
    base_tuned = RandomForestClassifier(
        class_weight="balanced", random_state=RANDOM_SEED, n_jobs=-1
    )
    search = RandomizedSearchCV(
        base_tuned, param_dist, n_iter=20, scoring="average_precision",
        cv=cv, random_state=RANDOM_SEED, n_jobs=-1, verbose=0,
    )
    search.fit(X_train_smote, y_train_smote)

tuned_model = search.best_estimator_
print(f"  Best params: {search.best_params_}")

# Re-evaluate tuned model
tuned_res = evaluate(
    tuned_model,
    X_train_scaled if best_name == "XGBoost" else X_train_smote,
    y_train if best_name == "XGBoost" else y_train_smote,
    X_test_scaled, y_test,
    f"{best_name} (Tuned)",
)


# ── Feature Importance ─────────────────────────────────────────────────────────
print("\n  Generating feature importance plot...")

importances = tuned_model.feature_importances_
feat_df = pd.DataFrame({"feature": FEATURE_COLUMNS, "importance": importances})
feat_df = feat_df.sort_values("importance", ascending=True)

fig, ax = plt.subplots(figsize=(7, 5))
bars = ax.barh(feat_df["feature"], feat_df["importance"], color="#6366f1", edgecolor="white")
ax.set_title(f"Feature Importance - {best_name} (Tuned)", fontsize=13, fontweight="bold")
ax.set_xlabel("Importance Score")
for bar, val in zip(bars, feat_df["importance"]):
    ax.text(val + 0.002, bar.get_y() + bar.get_height() / 2,
            f"{val:.3f}", va="center", fontsize=9)
fig.tight_layout()
fig.savefig(os.path.join(PLOTS_DIR, "feature_importance.png"), dpi=120)
plt.close(fig)


# ── 8. Save Final Model and Metrics ───────────────────────────────────────────
print("\n[7/7] Saving model and metrics...")

joblib.dump(tuned_model, MODEL_PATH)
print(f"  Model saved  -> {MODEL_PATH}")

# Build comparison table and export as JSON for the Express API
import json

all_results = {k: {
    "precision": v["precision"],
    "recall": v["recall"],
    "f1": v["f1"],
    "roc_auc": v["roc_auc"],
    "pr_auc": v["pr_auc"],
} for k, v in results.items()}

all_results[f"{best_name} (Tuned)"] = {
    "precision": tuned_res["precision"],
    "recall": tuned_res["recall"],
    "f1": tuned_res["f1"],
    "roc_auc": tuned_res["roc_auc"],
    "pr_auc": tuned_res["pr_auc"],
}

with open(METRICS_PATH, "w") as f:
    json.dump(all_results, f, indent=2)
print(f"  Metrics saved -> {METRICS_PATH}")

print("\nTraining complete. Run: node server.js")
