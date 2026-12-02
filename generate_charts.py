import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import copy
import numpy as np
import matplotlib
matplotlib.use("Agg")  # Non-GUI backend for saving PNGs on macOS
import matplotlib.pyplot as plt

# Import xgboost and sklearn 
from xgboost import XGBClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    roc_curve,
    roc_auc_score,
    precision_recall_curve,
    average_precision_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
)

import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

# Setup & Reproducibility
os.makedirs("charts", exist_ok=True)
torch.manual_seed(42)
np.random.seed(42)
device = torch.device("cpu")

plt.rcParams.update({
    "font.size": 11,
    "axes.titlesize": 13,
    "axes.titleweight": "bold",
    "axes.labelsize": 11,
    "legend.fontsize": 10,
    "figure.dpi": 300,
})

# load preprocessed data
raw = np.load("shoppers_preprocessed.npz", allow_pickle=True)
X_train, y_train = raw["X_train"], raw["y_train"]
X_val, y_val = raw["X_val"], raw["y_val"]
X_test, y_test = raw["X_test"], raw["y_test"]
feature_names = raw["feature_names"].tolist()

n_pos = int(y_train.sum())
n_neg = int(len(y_train) - n_pos)
pos_weight_val = n_neg / n_pos

# -------------------------------------------------------------------------
# fit all 4 models with the validated parameters
# -------------------------------------------------------------------------
print("Training Logistic Regression...")
logreg = LogisticRegression(C=0.01, class_weight="balanced", max_iter=1000, random_state=42)
logreg.fit(X_train, y_train)
logreg_probs = logreg.predict_proba(X_test)[:, 1]
logreg_preds = (logreg_probs >= 0.55).astype(int)

print("Training XGBoost (GBDT)...")
xgb = XGBClassifier(
    n_estimators=500,
    learning_rate=0.05,
    max_depth=4,
    subsample=0.8,
    colsample_bytree=0.8,
    scale_pos_weight=pos_weight_val,
    eval_metric="aucpr",
    early_stopping_rounds=25,
    random_state=42,
    n_jobs=1, 
)
xgb.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
xgb_probs = xgb.predict_proba(X_test)[:, 1]
xgb_preds = (xgb_probs >= 0.73).astype(int)

print("Training MLP (64 -> 32)...")
class ShopperMLP(nn.Module):
    def __init__(self, in_features: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(32, 1),
        )
    def forward(self, x):
        return self.net(x).squeeze(-1)

mlp = ShopperMLP(X_train.shape[1]).to(device)
criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_weight_val], dtype=torch.float32, device=device))
optimizer = torch.optim.Adam(mlp.parameters(), lr=1e-3, weight_decay=1e-4)
train_loader = DataLoader(TensorDataset(torch.tensor(X_train), torch.tensor(y_train, dtype=torch.float32)), batch_size=64, shuffle=True)

best_val_pr, best_weights, wait = -1.0, None, 0
for epoch in range(1, 151):
    mlp.train()
    for xb, yb in train_loader:
        xb, yb = xb.to(device), yb.to(device)
        optimizer.zero_grad()
        loss = criterion(mlp(xb), yb)
        loss.backward()
        optimizer.step()
    mlp.eval()
    with torch.no_grad():
        vp = torch.sigmoid(mlp(torch.tensor(X_val, device=device))).cpu().numpy()
    v_pr = average_precision_score(y_val, vp)
    if v_pr > best_val_pr:
        best_val_pr, best_weights, wait = v_pr, copy.deepcopy(mlp.state_dict()), 0
    else:
        wait += 1
        if wait >= 15:
            break

mlp.load_state_dict(best_weights)
mlp.eval()
with torch.no_grad():
    mlp_probs = torch.sigmoid(mlp(torch.tensor(X_test, device=device))).cpu().numpy()
mlp_preds = (mlp_probs >= 0.75).astype(int)

print("Training Autoencoder...")
class ShopperAutoencoder(nn.Module):
    def __init__(self, in_features: int):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(in_features, 32), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(32, 12), nn.ReLU(),
        )
        self.decoder = nn.Sequential(
            nn.Linear(12, 32), nn.ReLU(),
            nn.Linear(32, in_features),
        )
    def forward(self, x):
        return self.decoder(self.encoder(x))

ae = ShopperAutoencoder(X_train.shape[1]).to(device)
ae_opt = torch.optim.Adam(ae.parameters(), lr=1e-3, weight_decay=1e-4)
ae_loader = DataLoader(TensorDataset(torch.tensor(X_train[y_train == 0])), batch_size=64, shuffle=True)

for epoch in range(1, 151):
    ae.train()
    for (xb,) in ae_loader:
        xb = xb.to(device)
        ae_opt.zero_grad()
        loss = nn.functional.mse_loss(ae(xb), xb)
        loss.backward()
        ae_opt.step()

ae.eval()
with torch.no_grad():
    x_test_t = torch.tensor(X_test, device=device)
    ae_scores = torch.mean((x_test_t - ae(x_test_t)) ** 2, dim=1).cpu().numpy()
ae_preds = (ae_scores >= 0.03446).astype(int)

# Store results for plotting
models = [
    ("XGBoost (GBDT)", xgb_probs, xgb_preds, "#1f77b4"),
    ("MLP (64 → 32)", mlp_probs, mlp_preds, "#ff7f0e"),
    ("Logistic Regression", logreg_probs, logreg_preds, "#2ca02c"),
    ("Autoencoder (Unsupervised)", ae_scores, ae_preds, "#d62728"),
]

# -------------------------------------------------------------------------
# Chart 1: ROC Curves
# -------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(7.5, 5.5))
for name, scores, _, color in models:
    fpr, tpr, _ = roc_curve(y_test, scores)
    auc_val = roc_auc_score(y_test, scores)
    ax.plot(fpr, tpr, label=f"{name} (AUC = {auc_val:.4f})", color=color, linewidth=2.2)

ax.plot([0, 1], [0, 1], "k--", alpha=0.5, label="Random Chance (AUC = 0.5000)")
ax.set_title("ROC Curves — Online Purchase Prediction (Test Set)")
ax.set_xlabel("False Positive Rate")
ax.set_ylabel("True Positive Rate (Recall)")
ax.legend(loc="lower right", frameon=True)
ax.grid(alpha=0.25)
plt.tight_layout()
plt.savefig("charts/roc_curves.png")
plt.close()

# -------------------------------------------------------------------------
# Chart 2: Precision-Recall Curves
# -------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(7.5, 5.5))
for name, scores, _, color in models:
    prec, rec, _ = precision_recall_curve(y_test, scores)
    pr_auc = average_precision_score(y_test, scores)
    ax.plot(rec, prec, label=f"{name} (PR-AUC = {pr_auc:.4f})", color=color, linewidth=2.2)

baseline_rate = y_test.mean()
ax.axhline(baseline_rate, color="k", linestyle="--", alpha=0.5, label=f"No-Skill Baseline ({baseline_rate:.3f})")
ax.set_title("Precision-Recall Curves — Imbalanced Class Evaluation")
ax.set_xlabel("Recall (Purchase Class)")
ax.set_ylabel("Precision (Purchase Class)")
ax.legend(loc="upper right", frameon=True)
ax.grid(alpha=0.25)
plt.tight_layout()
plt.savefig("charts/pr_curves.png")
plt.close()

# -------------------------------------------------------------------------
# Chart 3: Top 10 Feature Importance (XGBoost)
# -------------------------------------------------------------------------
importances = xgb.feature_importances_
top_idx = np.argsort(importances)[-10:]  # ascending for horizontal bar chart
top_names = [feature_names[i] for i in top_idx]
top_vals = importances[top_idx]

fig, ax = plt.subplots(figsize=(8, 5))
bars = ax.barh(top_names, top_vals, color="#1f77b4", edgecolor="none", height=0.65)
ax.set_title("Top 10 Predictive Features (XGBoost Gain Importance)")
ax.set_xlabel("Relative Feature Importance")
ax.set_xlim(0, max(top_vals) * 1.18)
ax.grid(axis="x", alpha=0.25)

for bar, val in zip(bars, top_vals):
    ax.text(val + 0.004, bar.get_y() + bar.get_height() / 2, f"{val:.3f}", va="center", fontsize=10)

plt.tight_layout()
plt.savefig("charts/xgb_feature_importance.png")
plt.close()

# -------------------------------------------------------------------------
# Chart 4: 2x2 Confusion Matrices
# -------------------------------------------------------------------------
fig, axes = plt.subplots(2, 2, figsize=(9, 7.5))
for ax, (name, _, preds, _) in zip(axes.flat, models):
    cm = confusion_matrix(y_test, preds)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["No Purchase", "Purchase"])
    disp.plot(ax=ax, cmap="Blues", colorbar=False, values_format="d")
    ax.set_title(name, fontsize=11.5)

plt.suptitle("Test Set Confusion Matrices (Tuned Thresholds)", fontsize=14, fontweight="bold", y=0.99)
plt.tight_layout()
plt.savefig("charts/confusion_matrices.png")
plt.close()

print("Saved all 4 high-resolution charts to ./charts/")