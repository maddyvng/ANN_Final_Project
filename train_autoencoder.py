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

# filter training data to non-buyer sessions (y == 0) 
X_train_normal = X_train[y_train == 0]
X_val_normal = X_val[y_val == 0]

print(f"Training Autoencoder on {len(X_train_normal):,} non-buyer sessions only.")

train_loader = DataLoader(
    TensorDataset(torch.tensor(X_train_normal)),
    batch_size=64,
    shuffle=True,
)

# 2. define symmetric Autoencoder (73 -> 32 -> 12 -> 32 -> 73)
class ShopperAutoencoder(nn.Module):
    def __init__(self, in_features: int):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(in_features, 32),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(32, 12),
            nn.ReLU(),
        )
        self.decoder = nn.Sequential(
            nn.Linear(12, 32),
            nn.ReLU(),
            nn.Linear(32, in_features),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.encoder(x))

model = ShopperAutoencoder(X_train.shape[1]).to(device)
criterion = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)

@torch.no_grad()
def reconstruction_errors(X_np: np.ndarray) -> np.ndarray:
    model.eval()
    x_tensor = torch.tensor(X_np, device=device)
    recon = model(x_tensor)
    # Per-session Mean Squared Error
    mse = torch.mean((x_tensor - recon) ** 2, dim=1)
    return mse.cpu().numpy()

# 3. train with Early Stopping on normal validation reconstruction loss
best_val_loss = float("inf")
best_weights = None
best_epoch = 0
patience = 15
wait = 0

for epoch in range(1, 151):
    model.train()
    for (xb,) in train_loader:
        xb = xb.to(device)
        optimizer.zero_grad()
        loss = criterion(model(xb), xb)
        loss.backward()
        optimizer.step()

    val_normal_loss = float(np.mean(reconstruction_errors(X_val_normal)))
    if val_normal_loss < best_val_loss:
        best_val_loss = val_normal_loss
        best_weights = copy.deepcopy(model.state_dict())
        best_epoch = epoch
        wait = 0
    else:
        wait += 1
        if wait >= patience:
            break

model.load_state_dict(best_weights)
print(f"Best epoch: {best_epoch} (Normal Val MSE: {best_val_loss:.5f})")

# 4. tune reconstruction error threshold on full X_val (maximizing F1)
val_errors = reconstruction_errors(X_val)
candidate_thresholds = np.quantile(val_errors, np.linspace(0.50, 0.95, 91))
best_thresh = max(
    candidate_thresholds,
    key=lambda t: f1_score(y_val, (val_errors >= t).astype(int)),
)
print(f"Optimal MSE threshold (from val F1): {best_thresh:.5f}")

# 5. final evaluation on X_test
test_errors = reconstruction_errors(X_test)
test_preds = (test_errors >= best_thresh).astype(int)

print("\n--- Reconstruction Error Summary (Test Set) ---")
print(f"Mean MSE (Non-Buyers) : {test_errors[y_test == 0].mean():.5f}")
print(f"Mean MSE (Buyers)     : {test_errors[y_test == 1].mean():.5f}")

print(f"\n--- Test Results (Tuned MSE >= {best_thresh:.5f}) ---")
print(classification_report(y_test, test_preds, target_names=["No Purchase", "Purchase"]))

print(f"ROC-AUC : {roc_auc_score(y_test, test_errors):.4f}")
print(f"PR-AUC  : {average_precision_score(y_test, test_errors):.4f}")
print("Confusion Matrix:\n", confusion_matrix(y_test, test_preds))