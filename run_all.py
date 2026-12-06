from __future__ import annotations

import argparse
import copy
import os
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    roc_auc_score,
)
from xgboost import XGBClassifier

from preprocess_data import NUMERIC_FEATURES, CATEGORICAL_FEATURES, load_shoppers, save_npz
from train_transformer import ShopperTransformer  # model definition only

ALL_MODELS = ["logreg", "xgb", "mlp", "transformer", "autoencoder"]
PRETTY = {
    "logreg": "Logistic Regression",
    "xgb": "XGBoost (GBDT)",
    "mlp": "MLP (64 -> 32)",
    "transformer": "FT-Transformer",
    "autoencoder": "Autoencoder (unsupervised)",
}
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# shared helpers
# 
def set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)


def tune_threshold(y_true, scores, lo=0.2, hi=0.8, n=61, quantile=False):
    if quantile:
        grid = np.quantile(scores, np.linspace(0.50, 0.95, 91))
    else:
        grid = np.linspace(lo, hi, n)
    return float(max(grid, key=lambda t: f1_score(y_true, (scores >= t).astype(int))))


def score_rows(model_key, seed, y_true, scores, threshold, best_epoch, seconds):
    preds = (scores >= threshold).astype(int)
    p, r, f, sup = precision_recall_fscore_support(y_true, preds, labels=[0, 1], zero_division=0)
    tn, fp, fn, tp = confusion_matrix(y_true, preds, labels=[0, 1]).ravel()
    macro_f1 = float(np.mean(f))

    row = {
        "model": PRETTY[model_key],
        "model_key": model_key,
        "seed": seed,
        "roc_auc": roc_auc_score(y_true, scores),
        "pr_auc": average_precision_score(y_true, scores),
        "threshold": threshold,
        "accuracy": (tp + tn) / len(y_true),
        "macro_f1": macro_f1,
        "precision_nobuy": p[0], "recall_nobuy": r[0], "f1_nobuy": f[0], "support_nobuy": int(sup[0]),
        "precision_buy": p[1], "recall_buy": r[1], "f1_buy": f[1], "support_buy": int(sup[1]),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
        "best_epoch": best_epoch,
        "train_seconds": round(seconds, 1),
    }
    return row


def train_torch(model, loaders, eval_fn, monitor, max_epochs=150, patience=15,
                optimizer=None, criterion=None, clip=None, unsupervised=False):
    train_loader = loaders
    best_score, best_weights, best_epoch, wait = (None, None, 0, 0)

    for epoch in range(1, max_epochs + 1):
        model.train()
        for batch in train_loader:
            batch = [b.to(DEVICE) for b in batch]
            optimizer.zero_grad()
            if unsupervised:
                (xb,) = batch
                loss = criterion(model(xb), xb)
            else:
                *inputs, yb = batch
                loss = criterion(model(*inputs), yb)
            loss.backward()
            if clip:
                nn.utils.clip_grad_norm_(model.parameters(), clip)
            optimizer.step()

        current = eval_fn()
        better = best_score is None or monitor(current, best_score)
        if better:
            best_score, best_weights, best_epoch, wait = current, copy.deepcopy(model.state_dict()), epoch, 0
        else:
            wait += 1
            if wait >= patience:
                break

    model.load_state_dict(best_weights)
    return best_epoch


# run the five models: each returns (val_scores, test_scores, best_epoch)
def run_logreg(d, seed):
    best = (None, -1.0)
    for c in [0.001, 0.01, 0.1, 1.0, 10.0]:
        clf = LogisticRegression(C=c, class_weight="balanced", max_iter=1000, random_state=seed)
        clf.fit(d["X_train"], d["y_train"])
        ap = average_precision_score(d["y_val"], clf.predict_proba(d["X_val"])[:, 1])
        if ap > best[1]:
            best = (clf, ap)
    clf = best[0]
    return clf.predict_proba(d["X_val"])[:, 1], clf.predict_proba(d["X_test"])[:, 1], None


def run_xgb(d, seed):
    clf = XGBClassifier(
        n_estimators=500, learning_rate=0.05, max_depth=4, subsample=0.8,
        colsample_bytree=0.8, scale_pos_weight=d["pos_weight"], eval_metric="aucpr",
        early_stopping_rounds=25, random_state=seed, n_jobs=1,
    )
    clf.fit(d["X_train"], d["y_train"], eval_set=[(d["X_val"], d["y_val"])], verbose=False)
    return (clf.predict_proba(d["X_val"])[:, 1],
            clf.predict_proba(d["X_test"])[:, 1],
            int(clf.best_iteration))


class ShopperMLP(nn.Module):
    def __init__(self, in_features: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, 64), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(64, 32), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(32, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


def run_mlp(d, seed):
    model = ShopperMLP(d["X_train"].shape[1]).to(DEVICE)
    criterion = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor([d["pos_weight"]], dtype=torch.float32, device=DEVICE))
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    loader = DataLoader(
        TensorDataset(torch.tensor(d["X_train"]), torch.tensor(d["y_train"], dtype=torch.float32)),
        batch_size=64, shuffle=True)

    @torch.no_grad()
    def probs(X):
        model.eval()
        return torch.sigmoid(model(torch.tensor(X, device=DEVICE))).cpu().numpy()

    best_epoch = train_torch(
        model, loader,
        eval_fn=lambda: average_precision_score(d["y_val"], probs(d["X_val"])),
        monitor=lambda new, old: new > old,
        optimizer=opt, criterion=criterion)
    return probs(d["X_val"]), probs(d["X_test"]), best_epoch


def run_transformer(d, seed):
    n_num = len(NUMERIC_FEATURES) - (1 if d.get("dropped_page_values") else 0)
    model = ShopperTransformer(n_num, d["cat_cardinalities"]).to(DEVICE)
    criterion = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor([d["pos_weight"]], dtype=torch.float32, device=DEVICE))
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-5)
    loader = DataLoader(
        TensorDataset(torch.tensor(d["X_train"][:, :n_num]),
                      torch.tensor(d["cat_codes_train"]),
                      torch.tensor(d["y_train"], dtype=torch.float32)),
        batch_size=64, shuffle=True)

    @torch.no_grad()
    def probs(X, codes):
        model.eval()
        logits = model(torch.tensor(X[:, :n_num], device=DEVICE), torch.tensor(codes, device=DEVICE))
        return torch.sigmoid(logits).cpu().numpy()

    best_epoch = train_torch(
        model, loader,
        eval_fn=lambda: average_precision_score(d["y_val"], probs(d["X_val"], d["cat_codes_val"])),
        monitor=lambda new, old: new > old,
        optimizer=opt, criterion=criterion, clip=1.0)
    return (probs(d["X_val"], d["cat_codes_val"]),
            probs(d["X_test"], d["cat_codes_test"]),
            best_epoch)


class ShopperAutoencoder(nn.Module):
    def __init__(self, in_features: int):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(in_features, 32), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(32, 12), nn.ReLU())
        self.decoder = nn.Sequential(
            nn.Linear(12, 32), nn.ReLU(),
            nn.Linear(32, in_features))

    def forward(self, x):
        return self.decoder(self.encoder(x))


def run_autoencoder(d, seed):
    X_train_normal = d["X_train"][d["y_train"] == 0]
    X_val_normal = d["X_val"][d["y_val"] == 0]
    model = ShopperAutoencoder(d["X_train"].shape[1]).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    loader = DataLoader(TensorDataset(torch.tensor(X_train_normal)), batch_size=64, shuffle=True)

    @torch.no_grad()
    def errors(X):
        model.eval()
        t = torch.tensor(X, device=DEVICE)
        return torch.mean((t - model(t)) ** 2, dim=1).cpu().numpy()

    best_epoch = train_torch(
        model, loader,
        eval_fn=lambda: float(np.mean(errors(X_val_normal))),
        monitor=lambda new, old: new < old,          # lower reconstruction loss is better
        optimizer=opt, criterion=nn.MSELoss(), unsupervised=True)
    return errors(d["X_val"]), errors(d["X_test"]), best_epoch


RUNNERS = {
    "logreg": run_logreg, "xgb": run_xgb, "mlp": run_mlp,
    "transformer": run_transformer, "autoencoder": run_autoencoder,
}


# driver
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", type=int, nargs="+", default=[42])
    ap.add_argument("--models", nargs="+", default=ALL_MODELS, choices=ALL_MODELS)
    ap.add_argument("--csv", default="online_shoppers_intention.csv")
    ap.add_argument("--drop-page-values", action="store_true",
                    help="the ablation: rebuild the data without the PageValues column")
    ap.add_argument("--outdir", default="results")
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)

    data = load_shoppers(args.csv, drop_page_values=args.drop_page_values, verbose=True)
    data["dropped_page_values"] = args.drop_page_values
    args.baseline_rate = float(data["y_test"].mean())
    print()

    rows = []
    for seed in args.seeds:
        for key in args.models:
            set_seed(seed)
            t0 = time.time()
            val_scores, test_scores, best_epoch = RUNNERS[key](data, seed)
            elapsed = time.time() - t0

            thresh = tune_threshold(data["y_val"], val_scores, quantile=(key == "autoencoder"))
            row = score_rows(key, seed, data["y_test"], test_scores, thresh, best_epoch, elapsed)
            rows.append(row)
            print(f"  {row['model']:<28} seed={seed:<5} "
                  f"PR-AUC={row['pr_auc']:.4f}  ROC-AUC={row['roc_auc']:.4f}  "
                  f"thresh={thresh:.4f}  ({elapsed:.0f}s)")

    write_outputs(rows, args)


def write_outputs(rows, args):
    import csv

    wide_path = os.path.join(args.outdir, "results_wide.csv")
    with open(wide_path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    long_path = os.path.join(args.outdir, "results_long.csv")
    skip = {"model", "model_key", "seed"}
    with open(long_path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["model", "seed", "metric", "value"])
        for r in rows:
            for k, v in r.items():
                if k not in skip:
                    w.writerow([r["model"], r["seed"], k, v])

    header = ["Model", "Seed", "ROC-AUC", "PR-AUC", "Thresh", "Acc",
              "Prec (buy)", "Rec (buy)", "F1 (buy)", "Macro F1", "TN", "FP", "FN", "TP", "Epoch"]
    lines = ["| " + " | ".join(header) + " |",
             "| " + " | ".join("---" for _ in header) + " |"]
    for r in sorted(rows, key=lambda r: (-r["pr_auc"], r["seed"])):
        lines.append("| " + " | ".join([
            r["model"], str(r["seed"]),
            f"{r['roc_auc']:.4f}", f"{r['pr_auc']:.4f}", f"{r['threshold']:.4f}",
            f"{r['accuracy']:.4f}", f"{r['precision_buy']:.3f}", f"{r['recall_buy']:.3f}",
            f"{r['f1_buy']:.3f}", f"{r['macro_f1']:.3f}",
            str(r["tn"]), str(r["fp"]), str(r["fn"]), str(r["tp"]),
            "-" if r["best_epoch"] is None else str(r["best_epoch"]),
        ]) + " |")
    table = "\n".join(lines)

    md_path = os.path.join(args.outdir, "results_table.md")
    note = "PageValues dropped (ablation)" if args.drop_page_values else "all features"
    with open(md_path, "w") as fh:
        fh.write(
            f"# Test-set results ({note})\n\n"
            f"No-skill PR-AUC baseline (test buyer rate): {args.baseline_rate:.4f}\n\n"
            f"Generated by `python run_all.py --seeds {' '.join(str(s) for s in args.seeds)}`.\n\n"
            f"{table}\n")

    print(f"\n{'=' * 110}\nTEST-SET RESULTS (sorted by PR-AUC)\n{'=' * 110}")
    print(table)

    if len({r["seed"] for r in rows}) > 1:
        print(f"\n{'=' * 60}\nACROSS SEEDS (PR-AUC)\n{'=' * 60}")
        print(f"| {'Model':<28} | {'mean':>6} | {'std':>6} | {'min':>6} | {'max':>6} |")
        print(f"| {'-' * 28} | {'-' * 6} | {'-' * 6} | {'-' * 6} | {'-' * 6} |")
        for key in ALL_MODELS:
            vals = [r["pr_auc"] for r in rows if r["model_key"] == key]
            if vals:
                std = np.std(vals, ddof=1) if len(vals) > 1 else 0.0
                print(f"| {PRETTY[key]:<28} | {np.mean(vals):6.4f} | {std:6.4f} "
                      f"| {min(vals):6.4f} | {max(vals):6.4f} |")

    print(f"\nWrote {wide_path}, {long_path}, {md_path}")


if __name__ == "__main__":
    main()
