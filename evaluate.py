"""Model-evaluation toolkit: stratified CV, confusion matrix, ROC-AUC, PR curve
on an imbalanced dataset (breast cancer, malignant downsampled to ~5%)."""
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (confusion_matrix, ConfusionMatrixDisplay, roc_curve,
    roc_auc_score, precision_recall_curve, average_precision_score,
    accuracy_score, f1_score, precision_score, recall_score)

SEED, K = 42, 5
rng = np.random.RandomState(SEED)

# ---- 1. Imbalanced dataset: positive class = malignant (rare) ----
X, y = load_breast_cancer(return_X_y=True)
y = 1 - y                                   # 1 = malignant
pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
keep_pos = rng.choice(pos, size=int(len(neg) * 0.05 / 0.95), replace=False)
idx = np.concatenate([neg, keep_pos]); X, y = X[idx], y[idx]
print(f"Samples: {len(y)} | positives: {y.sum()} ({y.mean():.1%})")

# ---- 2. Models (same data) ----
models = {
    "Baseline (majority)": DummyClassifier(strategy="most_frequent"),
    "Logistic Regression": make_pipeline(StandardScaler(),
        LogisticRegression(max_iter=1000, class_weight="balanced", random_state=SEED)),
    "Random Forest": RandomForestClassifier(n_estimators=300, class_weight="balanced",
        random_state=SEED),
}

# ---- 3. Stratified k-fold CV: mean ± std ----
skf = StratifiedKFold(n_splits=K, shuffle=True, random_state=SEED)
scoring = ["accuracy", "f1", "precision", "recall", "roc_auc", "average_precision"]
import warnings; warnings.filterwarnings("ignore")
rows = []
for name, m in models.items():
    r = cross_validate(m, X, y, cv=skf, scoring=scoring)
    row = {"model": name}
    for s in scoring:
        v = r[f"test_{s}"]; row[s] = f"{v.mean():.3f} ± {v.std():.3f}"
    rows.append(row)
cv_df = pd.DataFrame(rows).set_index("model")
print(f"\n{K}-fold stratified CV (mean ± std)\n", cv_df.to_string())
cv_df.to_csv("cv_results.csv")

# ---- 4. Held-out test set ----
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, stratify=y, random_state=SEED)
probs, preds = {}, {}
for name, m in models.items():
    m.fit(X_tr, y_tr)
    preds[name] = m.predict(X_te)
    probs[name] = m.predict_proba(X_te)[:, 1]

print("\nHeld-out test set")
test_rows = []
for n in models:
    test_rows.append({"model": n,
        "accuracy": accuracy_score(y_te, preds[n]),
        "precision": precision_score(y_te, preds[n], zero_division=0),
        "recall": recall_score(y_te, preds[n]),
        "f1": f1_score(y_te, preds[n]),
        "roc_auc": roc_auc_score(y_te, probs[n]),
        "avg_precision": average_precision_score(y_te, probs[n])})
test_df = pd.DataFrame(test_rows).set_index("model").round(3)
print(test_df.to_string()); test_df.to_csv("test_results.csv")

# ---- 5. Confusion matrices ----
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
for ax, n in zip(axes, models):
    ConfusionMatrixDisplay(confusion_matrix(y_te, preds[n]),
        display_labels=["Benign", "Malignant"]).plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title(n)
plt.tight_layout(); plt.savefig("confusion_matrices.png", dpi=150); plt.close()

# ---- 6. ROC + PR curves ----
real = [n for n in models if not n.startswith("Baseline")]
fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 5))
for n in real:
    fpr, tpr, _ = roc_curve(y_te, probs[n])
    a1.plot(fpr, tpr, label=f"{n} (AUC={roc_auc_score(y_te, probs[n]):.3f})")
    p, r, _ = precision_recall_curve(y_te, probs[n])
    a2.plot(r, p, label=f"{n} (AP={average_precision_score(y_te, probs[n]):.3f})")
a1.plot([0, 1], [0, 1], "k--", label="Chance"); a1.set(title="ROC curve", xlabel="FPR", ylabel="TPR")
a2.axhline(y_te.mean(), color="k", ls="--", label=f"No-skill ({y_te.mean():.2f})")
a2.set(title="Precision-Recall curve", xlabel="Recall", ylabel="Precision")
a1.legend(); a2.legend(); plt.tight_layout(); plt.savefig("roc_pr_curves.png", dpi=150)
print("\nSaved: confusion_matrices.png, roc_pr_curves.png, cv_results.csv, test_results.csv")
