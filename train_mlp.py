import copy
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import (
    classification_report,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
)

# reproducibility
torch.manual_seed(42)
np.random.seed(42)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 1. load preprocessed splits
raw = np.load("shoppers_preprocessed.npz", allow_pickle=True)
X_train, y_train = raw["X_train"], raw["y_train"]
X_val, y_val = raw["X_val"], raw["y_val"]
X_test, y_test = raw["X_test"], raw["y_test"]

n_pos = int(y_train.sum())
n_neg = int(len(y_train) - n_pos)
pos_weight = torch.tensor([n_neg / n_pos], dtype=torch.float32, device=device)

train_loader = DataLoader(
    TensorDataset(torch.tensor(X_train), torch.tensor(y_train, dtype=torch.float32)),
    batch_size=64,
    shuffle=True,
)

# 2. define MLP matching (Input -> 64 -> 32 -> 1)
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

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)

model = ShopperMLP(X_train.shape[1]).to(device)
criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)

# helper to get predicted probabilities
@torch.no_grad()
def predict_probs(X_np: np.ndarray) -> np.ndarray:
    model.eval()
    logits = model(torch.tensor(X_np, device=device))
    return torch.sigmoid(logits).cpu().numpy()

# 3. train with Early Stopping on Validation PR-AUC
best_val_pr_auc = -1.0
best_weights = None
best_epoch = 0
patience = 15
wait = 0

for epoch in range(1, 151):
    model.train()
    for xb, yb in train_loader:
        xb, yb = xb.to(device), yb.to(device)
        optimizer.zero_grad()
        loss = criterion(model(xb), yb)
        loss.backward()
        optimizer.step()

    val_probs = predict_probs(X_val)
    val_pr_auc = average_precision_score(y_val, val_probs)

    if val_pr_auc > best_val_pr_auc:
        best_val_pr_auc = val_pr_auc
        best_weights = copy.deepcopy(model.state_dict())
        best_epoch = epoch
        wait = 0
    else:
        wait += 1
        if wait >= patience:
            break

model.load_state_dict(best_weights)
print(f"Best epoch: {best_epoch} (Val PR-AUC: {best_val_pr_auc:.4f})")

# 4. tune probability threshold on X_val (maximizing F1)
val_probs = predict_probs(X_val)
thresholds = np.linspace(0.2, 0.8, 61)
best_thresh = max(thresholds, key=lambda t: f1_score(y_val, (val_probs >= t).astype(int)))
print(f"Optimal threshold (from val F1): {best_thresh:.2f}")

# 5. final evaluation on X_test
test_probs = predict_probs(X_test)
test_preds_default = (test_probs >= 0.50).astype(int)
test_preds_tuned = (test_probs >= best_thresh).astype(int)

print("\n--- Test Results (Default 0.50 Threshold) ---")
print(classification_report(y_test, test_preds_default, target_names=["No Purchase", "Purchase"]))

print(f"--- Test Results (Tuned {best_thresh:.2f} Threshold) ---")
print(classification_report(y_test, test_preds_tuned, target_names=["No Purchase", "Purchase"]))

print(f"ROC-AUC : {roc_auc_score(y_test, test_probs):.4f}")
print(f"PR-AUC  : {average_precision_score(y_test, test_probs):.4f}")
print("Confusion Matrix (Tuned):\n", confusion_matrix(y_test, test_preds_tuned))