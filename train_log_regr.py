import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
)

# 1. load the preprocessed splits
raw = np.load("shoppers_preprocessed.npz", allow_pickle=True)
X_train, y_train = raw["X_train"], raw["y_train"]
X_val, y_val = raw["X_val"], raw["y_val"]
X_test, y_test = raw["X_test"], raw["y_test"]
feature_names = raw["feature_names"].tolist()

# 2. tune regularization strength C on the validation set (maximizing PR-AUC)
best_c = None
best_val_pr_auc = -1.0
best_model = None

for c in [0.001, 0.01, 0.1, 1.0, 10.0]:
    clf = LogisticRegression(
        C=c,
        class_weight="balanced", 
        max_iter=1000,
        random_state=42,
    )
    clf.fit(X_train, y_train)
    val_probs = clf.predict_proba(X_val)[:, 1]
    val_pr_auc = average_precision_score(y_val, val_probs)
    
    if val_pr_auc > best_val_pr_auc:
        best_val_pr_auc = val_pr_auc
        best_c = c
        best_model = clf

print(f"Best C (from val PR-AUC): {best_c} (Val PR-AUC: {best_val_pr_auc:.4f})")

# 3. tune probability threshold on X_val (maximizing F1)
val_probs = best_model.predict_proba(X_val)[:, 1]
thresholds = np.linspace(0.2, 0.8, 61)
best_thresh = max(thresholds, key=lambda t: f1_score(y_val, (val_probs >= t).astype(int)))
print(f"Optimal threshold (from val F1): {best_thresh:.2f}")

# 4. final evaluation on X_test
test_probs = best_model.predict_proba(X_test)[:, 1]
test_preds_default = (test_probs >= 0.50).astype(int)
test_preds_tuned = (test_probs >= best_thresh).astype(int)

print("\n--- Test Results (Default 0.50 Threshold) ---")
print(classification_report(y_test, test_preds_default, target_names=["No Purchase", "Purchase"]))

print(f"--- Test Results (Tuned {best_thresh:.2f} Threshold) ---")
print(classification_report(y_test, test_preds_tuned, target_names=["No Purchase", "Purchase"]))

print(f"ROC-AUC : {roc_auc_score(y_test, test_probs):.4f}")
print(f"PR-AUC  : {average_precision_score(y_test, test_probs):.4f}")
print("Confusion Matrix (Tuned):\n", confusion_matrix(y_test, test_preds_tuned))

# 5. inspect largest positive & negative coefficients (odds/direction of impact)
coefs = best_model.coef_[0]
top_pos = np.argsort(coefs)[::-1][:5]
top_neg = np.argsort(coefs)[:5]

print("\n--- Top 5 Positive Drivers (Increase Purchase Likelihood) ---")
for idx in top_pos:
    print(f"{feature_names[idx]:<30} {coefs[idx]:+.4f}")

print("\n--- Top 5 Negative Drivers (Decrease Purchase Likelihood) ---")
for idx in top_neg:
    print(f"{feature_names[idx]:<30} {coefs[idx]:+.4f}")