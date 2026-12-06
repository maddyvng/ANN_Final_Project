from __future__ import annotations

import copy
import math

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

from preprocess_data import NUMERIC_FEATURES, CATEGORICAL_FEATURES

# reproducibility
torch.manual_seed(42)
np.random.seed(42)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# hyperparameters
D_MODEL = 64
N_HEADS = 8
N_LAYERS = 3
FF_MULT = 2
ATTN_DROPOUT = 0.2
FF_DROPOUT = 0.2
RESID_DROPOUT = 0.1
LR = 3e-4
WEIGHT_DECAY = 1e-5
BATCH_SIZE = 64
MAX_EPOCHS = 150
PATIENCE = 15

# 2. model
class FeatureTokenizer(nn.Module):
    def __init__(self, n_numeric: int, cardinalities: list[int], d_model: int):
        super().__init__()
        self.num_weight = nn.Parameter(torch.empty(n_numeric, d_model))
        self.num_bias = nn.Parameter(torch.empty(n_numeric, d_model))
        self.cat_embeddings = nn.ModuleList(
            nn.Embedding(c, d_model) for c in cardinalities
        )
        self.cls = nn.Parameter(torch.empty(1, 1, d_model))

        bound = 1.0 / math.sqrt(d_model)
        for p in (self.num_weight, self.num_bias, self.cls):
            nn.init.uniform_(p, -bound, bound)
        for emb in self.cat_embeddings:
            nn.init.uniform_(emb.weight, -bound, bound)

    def forward(self, x_num: torch.Tensor, x_cat: torch.Tensor) -> torch.Tensor:
        # (B, n_numeric) -> (B, n_numeric, d_model)
        num_tokens = x_num.unsqueeze(-1) * self.num_weight + self.num_bias
        # (B, n_categorical) -> (B, n_categorical, d_model)
        cat_tokens = torch.stack(
            [emb(x_cat[:, j]) for j, emb in enumerate(self.cat_embeddings)], dim=1
        )
        cls = self.cls.expand(x_num.shape[0], -1, -1)
        return torch.cat([cls, num_tokens, cat_tokens], dim=1)


class EncoderBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(
            d_model, n_heads, dropout=ATTN_DROPOUT, batch_first=True
        )
        self.drop = nn.Dropout(RESID_DROPOUT)
        self.norm2 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, d_model * FF_MULT),
            nn.GELU(),
            nn.Dropout(FF_DROPOUT),
            nn.Linear(d_model * FF_MULT, d_model),
        )

    def forward(self, x: torch.Tensor, need_weights: bool = False):
        h = self.norm1(x)
        attn_out, attn_w = self.attn(
            h, h, h, need_weights=need_weights, average_attn_weights=True
        )
        x = x + self.drop(attn_out)
        x = x + self.drop(self.ff(self.norm2(x)))
        return x, attn_w


class ShopperTransformer(nn.Module):
    def __init__(self, n_numeric: int, cardinalities: list[int]):
        super().__init__()
        self.tokenizer = FeatureTokenizer(n_numeric, cardinalities, D_MODEL)
        self.blocks = nn.ModuleList(
            EncoderBlock(D_MODEL, N_HEADS) for _ in range(N_LAYERS)
        )
        self.head = nn.Sequential(
            nn.LayerNorm(D_MODEL),
            nn.GELU(),
            nn.Linear(D_MODEL, 1),
        )

    def forward(self, x_num, x_cat, return_attention: bool = False):
        x = self.tokenizer(x_num, x_cat)
        last_attn = None
        for i, block in enumerate(self.blocks):
            want = return_attention and i == len(self.blocks) - 1
            x, attn_w = block(x, need_weights=want)
            if want:
                last_attn = attn_w
        logits = self.head(x[:, 0]).squeeze(-1)  # read out the CLS token
        if return_attention:
            return logits, last_attn
        return logits



# 3. train, evaluate, report
def main():
    # 1. load preprocessed splits
    raw = np.load("shoppers_preprocessed.npz", allow_pickle=True)
    y_train, y_val, y_test = raw["y_train"], raw["y_val"], raw["y_test"]
    cat_cardinalities = raw["cat_cardinalities"].tolist()

    # the numeric block is the leading slice of X; the one-hot tail is unused here
    n_numeric = len(NUMERIC_FEATURES)
    num_train = raw["X_train"][:, :n_numeric]
    num_val = raw["X_val"][:, :n_numeric]
    num_test = raw["X_test"][:, :n_numeric]

    cat_train = raw["cat_codes_train"]
    cat_val = raw["cat_codes_val"]
    cat_test = raw["cat_codes_test"]

    token_names = list(NUMERIC_FEATURES) + list(CATEGORICAL_FEATURES)
    assert cat_train.shape[1] == len(CATEGORICAL_FEATURES) == len(cat_cardinalities)

    n_pos = int(y_train.sum())
    n_neg = int(len(y_train) - n_pos)
    pos_weight = torch.tensor([n_neg / n_pos], dtype=torch.float32, device=device)

    print(f"Tokens per session: {1 + n_numeric + len(CATEGORICAL_FEATURES)} "
          f"(1 CLS + {n_numeric} numeric + {len(CATEGORICAL_FEATURES)} categorical)")
    print(f"Categorical cardinalities: {cat_cardinalities}")

    train_loader = DataLoader(
        TensorDataset(
            torch.tensor(num_train),
            torch.tensor(cat_train),
            torch.tensor(y_train, dtype=torch.float32),
        ),
        batch_size=BATCH_SIZE,
        shuffle=True,
    )



    model = ShopperTransformer(n_numeric, cat_cardinalities).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Trainable parameters: {n_params:,}")

    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)


    @torch.no_grad()
    def predict_probs(num_np: np.ndarray, cat_np: np.ndarray) -> np.ndarray:
        model.eval()
        logits = model(
            torch.tensor(num_np, device=device), torch.tensor(cat_np, device=device)
        )
        return torch.sigmoid(logits).cpu().numpy()


    # 3. train with early stopping on validation PR-AUC
    best_val_pr_auc = -1.0
    best_weights = None
    best_epoch = 0
    wait = 0

    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        for num_b, cat_b, yb in train_loader:
            num_b = num_b.to(device)
            cat_b = cat_b.to(device)
            yb = yb.to(device)
            optimizer.zero_grad()
            loss = criterion(model(num_b, cat_b), yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

        val_probs = predict_probs(num_val, cat_val)
        val_pr_auc = average_precision_score(y_val, val_probs)

        if val_pr_auc > best_val_pr_auc:
            best_val_pr_auc = val_pr_auc
            best_weights = copy.deepcopy(model.state_dict())
            best_epoch = epoch
            wait = 0
        else:
            wait += 1
            if wait >= PATIENCE:
                print(f"Early stopping at epoch {epoch} (no gain for {PATIENCE} epochs).")
                break

    model.load_state_dict(best_weights)
    print(f"Best epoch: {best_epoch} (Val PR-AUC: {best_val_pr_auc:.4f})")

    # 4. tune probability threshold on validation (maximizing F1)
    val_probs = predict_probs(num_val, cat_val)
    thresholds = np.linspace(0.2, 0.8, 61)
    best_thresh = max(thresholds, key=lambda t: f1_score(y_val, (val_probs >= t).astype(int)))
    print(f"Optimal threshold (from val F1): {best_thresh:.2f}")

    # 5. final evaluation on test
    test_probs = predict_probs(num_test, cat_test)
    test_preds_default = (test_probs >= 0.50).astype(int)
    test_preds_tuned = (test_probs >= best_thresh).astype(int)

    print("\n--- Test Results (Default 0.50 Threshold) ---")
    print(classification_report(y_test, test_preds_default, target_names=["No Purchase", "Purchase"]))

    print(f"--- Test Results (Tuned {best_thresh:.2f} Threshold) ---")
    print(classification_report(y_test, test_preds_tuned, target_names=["No Purchase", "Purchase"]))

    print(f"ROC-AUC : {roc_auc_score(y_test, test_probs):.4f}")
    print(f"PR-AUC  : {average_precision_score(y_test, test_probs):.4f}")
    print("Confusion Matrix (Tuned):\n", confusion_matrix(y_test, test_preds_tuned))

    # 6. which features does [CLS] attend to? (last layer, averaged over heads)
    model.eval()
    with torch.no_grad():
        _, attn = model(
            torch.tensor(num_test, device=device),
            torch.tensor(cat_test, device=device),
            return_attention=True,
        )
    # attn: (B, n_tokens, n_tokens); row 0 is the CLS query, columns 1: are features
    cls_attn = attn[:, 0, 1:].mean(dim=0).cpu().numpy()
    order = np.argsort(cls_attn)[::-1][:10]

    print("\n--- Top 10 Features by [CLS] Attention (last layer) ---")
    for idx in order:
        print(f"{token_names[idx]:<30} {cls_attn[idx]:.4f}")
    print("\nNote: attention weight is not a causal attribution. Compare it with the "
          "XGBoost gain ranking rather than reading it as a feature importance.")

if __name__ == "__main__":
    main()
