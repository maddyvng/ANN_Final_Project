import numpy as np
from xgboost import XGBClassifier
from sklearn.metrics import (
    classification_report,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
)

# 1.
# load from saved .npz file
raw = np.load("shoppers_preprocessed.npz", allow_pickle=True)
X_train, y_train = raw["X_train"], raw["y_train"]
X_val, y_val = raw["X_val"], raw["y_val"]
X_test, y_test = raw["X_test"], raw["y_test"]
feature_names = raw["feature_names"].tolist()

# compute pos_weight identically to load_shoppers()
n_pos = int(y_train.sum())
n_neg = int(len(y_train) - n_pos)
pos_weight = n_neg / n_pos

# 2. initialize & train XGBoost with early stopping on the validation set
model = XGBClassifier(
    n_estimators=500,
    learning_rate=0.05,
    max_depth=4,
    subsample=0.8,
    colsample_bytree=0.8,
    scale_pos_weight=pos_weight,   # Handles the ~84.5 / 15.5 imbalance
    eval_metric="aucpr",           # Optimizes Precision-Recall AUC 
    early_stopping_rounds=25,
    random_state=42,
    n_jobs=-1,
)

model.fit(
    X_train,
    y_train,
    eval_set=[(X_val, y_val)],
    verbose=False,
)

print(f"Best iteration: {model.best_iteration}")

# 3. tune probability threshold on X_val (scale_pos_weight shifts probabilities up)
val_probs = model.predict_proba(X_val)[:, 1]
thresholds = np.linspace(0.2, 0.8, 61)
best_thresh = max(thresholds, key=lambda t: f1_score(y_val, (val_probs >= t).astype(int)))
print(f"Optimal threshold (from val F1): {best_thresh:.2f}")

# 4. final evaluation on X_test
test_probs = model.predict_proba(X_test)[:, 1]
test_preds_default = (test_probs >= 0.50).astype(int)
test_preds_tuned = (test_probs >= best_thresh).astype(int)

print("\n--- Test Results (Default 0.50 Threshold) ---")
print(classification_report(y_test, test_preds_default, target_names=["No Purchase", "Purchase"]))

print(f"--- Test Results (Tuned {best_thresh:.2f} Threshold) ---")
print(classification_report(y_test, test_preds_tuned, target_names=["No Purchase", "Purchase"]))

print(f"ROC-AUC : {roc_auc_score(y_test, test_probs):.4f}")
print(f"PR-AUC  : {average_precision_score(y_test, test_probs):.4f}")
print("Confusion Matrix (Tuned):\n", confusion_matrix(y_test, test_preds_tuned))

# 5. top 10 Most Important Features
importances = model.feature_importances_
top_idx = np.argsort(importances)[::-1][:10]
print("\n--- Top 10 Features ---")
for idx in top_idx:
    print(f"{feature_names[idx]:<30} {importances[idx]:.4f}")