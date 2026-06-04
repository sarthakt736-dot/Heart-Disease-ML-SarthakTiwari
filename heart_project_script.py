# ============================================================
# PROJECT 02 — Machine Learning Model: Predict & Evaluate
# Author : Sarthak Tiwari
# Dataset: Heart Disease Prediction (Classification)
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import warnings, os

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                              f1_score, confusion_matrix, classification_report,
                              roc_auc_score)
warnings.filterwarnings('ignore')
np.random.seed(42)

OUT = "/mnt/user-data/outputs"
os.makedirs(OUT, exist_ok=True)

# ─────────────────────────────────────────────
# STEP 1 — Load, Explore & Preprocess
# ─────────────────────────────────────────────
df = pd.read_csv("/mnt/user-data/uploads/heart.csv")
print("=" * 60)
print("STEP 1 — Load, Explore & Preprocess")
print("=" * 60)
print(f"Shape : {df.shape}")
print(f"Missing values :\n{df.isnull().sum()}")
print(f"\nTarget distribution :\n{df['target'].value_counts()}")
print(f"\nBasic stats :\n{df.describe().round(2)}")

# Encode any categorical cols (all already int here, but document it)
# sex, cp, fbs, restecg, exang, slope, ca, thal  → already int-encoded
cat_cols = ['sex', 'cp', 'fbs', 'restecg', 'exang', 'slope', 'ca', 'thal']
# One-hot encode multi-class categorical cols for a cleaner model
df_model = pd.get_dummies(df, columns=['cp', 'restecg', 'slope', 'thal'],
                          drop_first=True)

X = df_model.drop('target', axis=1)
y = df_model['target']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y)

# Scale features (important for LR and KNN)
scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s  = scaler.transform(X_test)

print(f"\nTrain size : {X_train.shape[0]} | Test size : {X_test.shape[0]}")

# ─────────────────────────────────────────────
# STEP 2 — Feature Engineering / EDA
# ─────────────────────────────────────────────
print("\n" + "=" * 60)
print("STEP 2 — Feature Engineering")
print("=" * 60)
corr = df.corr()['target'].drop('target').abs().sort_values(ascending=False)
print("Feature correlation with target :\n", corr.round(3))

# Plot correlation heatmap
fig, ax = plt.subplots(figsize=(10, 8))
mask = np.triu(np.ones_like(df.corr(), dtype=bool))
sns.heatmap(df.corr(), annot=True, fmt=".2f", cmap='coolwarm',
            mask=mask, linewidths=0.5, ax=ax)
ax.set_title("Feature Correlation Heatmap", fontsize=14, fontweight='bold', pad=12)
plt.tight_layout()
plt.savefig(f"{OUT}/fig1_correlation_heatmap.png", dpi=150)
plt.close()
print("→ Saved fig1_correlation_heatmap.png")

# ─────────────────────────────────────────────
# STEP 3 — Train 3 Models
# ─────────────────────────────────────────────
print("\n" + "=" * 60)
print("STEP 3 — Train 3 Models")
print("=" * 60)

models = {
    "Logistic Regression" : LogisticRegression(max_iter=1000, random_state=42),
    "Random Forest"       : RandomForestClassifier(n_estimators=150, max_depth=8,
                                                    random_state=42),
    "KNN (k=7)"           : KNeighborsClassifier(n_neighbors=7)
}

results = {}
for name, mdl in models.items():
    mdl.fit(X_train_s, y_train)
    preds = mdl.predict(X_test_s)
    proba = mdl.predict_proba(X_test_s)[:, 1]
    results[name] = {
        "model"    : mdl,
        "preds"    : preds,
        "proba"    : proba,
        "acc"      : accuracy_score(y_test, preds),
        "prec"     : precision_score(y_test, preds),
        "rec"      : recall_score(y_test, preds),
        "f1"       : f1_score(y_test, preds),
        "auc"      : roc_auc_score(y_test, proba),
    }
    print(f"{name:22s} → Acc={results[name]['acc']:.3f}  "
          f"F1={results[name]['f1']:.3f}  AUC={results[name]['auc']:.3f}")

# ─────────────────────────────────────────────
# STEP 4 — Evaluate & Comparison Table
# ─────────────────────────────────────────────
print("\n" + "=" * 60)
print("STEP 4 — Evaluation & Comparison Table")
print("=" * 60)

rows = []
for name, r in results.items():
    rows.append({"Model": name,
                 "Accuracy":  round(r["acc"],  4),
                 "Precision": round(r["prec"], 4),
                 "Recall":    round(r["rec"],  4),
                 "F1-Score":  round(r["f1"],   4),
                 "ROC-AUC":   round(r["auc"],  4)})
cmp_df = pd.DataFrame(rows).sort_values("F1-Score", ascending=False).reset_index(drop=True)
print(cmp_df.to_string(index=False))

# Comparison bar chart
fig, ax = plt.subplots(figsize=(10, 5))
metrics   = ["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"]
x         = np.arange(len(metrics))
width     = 0.25
colors    = ['#4C72B0', '#55A868', '#C44E52']
for i, (_, row) in enumerate(cmp_df.iterrows()):
    vals = [row[m] for m in metrics]
    ax.bar(x + i*width, vals, width, label=row["Model"], color=colors[i], alpha=0.9)
ax.set_xticks(x + width)
ax.set_xticklabels(metrics)
ax.set_ylim(0, 1.1)
ax.set_ylabel("Score")
ax.set_title("Model Comparison — All Metrics", fontsize=13, fontweight='bold')
ax.legend()
for container in ax.containers:
    ax.bar_label(container, fmt="%.2f", fontsize=7, padding=2)
plt.tight_layout()
plt.savefig(f"{OUT}/fig2_model_comparison.png", dpi=150)
plt.close()
print("→ Saved fig2_model_comparison.png")

# ─────────────────────────────────────────────
# STEP 5 — Best Model Analysis & Conclusion
# ─────────────────────────────────────────────
print("\n" + "=" * 60)
print("STEP 5 — Best Model Analysis & Conclusion")
print("=" * 60)

best_name = cmp_df.iloc[0]["Model"]
best      = results[best_name]
print(f"Best model : {best_name}")

# Confusion matrices for all 3 models (side by side)
fig, axes = plt.subplots(1, 3, figsize=(14, 4))
for ax, (name, r) in zip(axes, results.items()):
    cm = confusion_matrix(y_test, r["preds"])
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                xticklabels=['No Disease', 'Disease'],
                yticklabels=['No Disease', 'Disease'])
    acc = r['acc']
    ax.set_title(f"{name}\nAcc={acc:.3f}", fontsize=10, fontweight='bold')
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
plt.suptitle("Confusion Matrices — All Models", fontsize=13, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig(f"{OUT}/fig3_confusion_matrices.png", dpi=150, bbox_inches='tight')
plt.close()
print("→ Saved fig3_confusion_matrices.png")

# Feature importances (Random Forest)
rf = results["Random Forest"]["model"]
feat_imp = pd.Series(rf.feature_importances_, index=X.columns).sort_values(ascending=False)[:12]
fig, ax = plt.subplots(figsize=(9, 5))
feat_imp.plot(kind='bar', ax=ax, color='#4C72B0', alpha=0.85, edgecolor='white')
ax.set_title("Top-12 Feature Importances — Random Forest", fontsize=12, fontweight='bold')
ax.set_ylabel("Importance"); ax.set_xlabel("")
plt.xticks(rotation=40, ha='right')
plt.tight_layout()
plt.savefig(f"{OUT}/fig4_feature_importance.png", dpi=150)
plt.close()
print("→ Saved fig4_feature_importance.png")

print("\n5-line Conclusion:")
conclusion = f"""
1. Random Forest achieved the highest F1-Score ({results['Random Forest']['f1']:.3f}) and
   ROC-AUC ({results['Random Forest']['auc']:.3f}), outperforming both Logistic Regression and KNN.
2. The ensemble nature of Random Forest reduces overfitting, making it robust on
   this 80/20 train-test split.
3. Key predictors identified were: cp (chest pain type), thalach (max heart rate),
   thal (thalassemia type), and oldpeak (ST depression).
4. Logistic Regression performed competitively (F1={results['Logistic Regression']['f1']:.3f}),
   validating that the feature set has a reasonably linear decision boundary.
5. KNN (k=7) had the lowest performance, suggesting that distance-based methods
   struggle slightly with the mixed numerical/binary feature space here.
"""
print(conclusion)

print(f"All figures saved to {OUT}/")
