from __future__ import annotations

import argparse
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from xgboost import XGBClassifier

from preprocess_data import load_shoppers
from run_all import ALL_MODELS, PRETTY, RUNNERS, set_seed, tune_threshold

OUTDIR = "blog_figures"
CACHE = os.path.join(OUTDIR, "_scores_cache.npz")
SEED = 42
STYLE = {
    "xgb":         ("#257de0", "-",   "XGBoost (GBDT)"),
    "transformer": ("#ec4647", "--",  "FT-Transformer"),
    "mlp":         ("#f2a600", "-.",  "MLP (64 → 32)"),
    "logreg":      ("#00b894", (0, (5, 1)), "Logistic Regression"),
    "autoencoder": ("#008a17", ":",   "Autoencoder (unsupervised)"),
}
ORDER = ["xgb", "transformer", "mlp", "logreg", "autoencoder"]

INK = "#191919"
INK_SOFT = "#666666"

plt.rcParams.update({
    "font.size": 11,
    "axes.titlesize": 13,
    "axes.titleweight": "bold",
    "axes.labelsize": 11,
    "axes.edgecolor": "#cccccc",
    "axes.labelcolor": INK,
    "text.color": INK,
    "xtick.color": INK_SOFT,
    "ytick.color": INK_SOFT,
    "legend.fontsize": 9.5,
    "legend.frameon": False,
    "figure.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.facecolor": "white",
})


# training / caching
def compute_scores(csv, skip_ablation):
    """Train every model once and return the test scores + tuned thresholds."""
    data = load_shoppers(csv, verbose=True)
    print()

    out = {"y_test": data["y_test"]}
    for key in ORDER:
        set_seed(SEED)
        val_scores, test_scores, _ = RUNNERS[key](data, SEED)
        thresh = tune_threshold(data["y_val"], val_scores, quantile=(key == "autoencoder"))
        out[f"score_{key}"] = test_scores
        out[f"thresh_{key}"] = thresh
        print(f"  {PRETTY[key]:<28} PR-AUC={average_precision_score(data['y_test'], test_scores):.4f} "
              f"thresh={thresh:.4f}")

    # XGBoost again
    xgb = XGBClassifier(
        n_estimators=500, learning_rate=0.05, max_depth=4, subsample=0.8,
        colsample_bytree=0.8, scale_pos_weight=data["pos_weight"], eval_metric="aucpr",
        early_stopping_rounds=25, random_state=SEED, n_jobs=1)
    xgb.fit(data["X_train"], data["y_train"],
            eval_set=[(data["X_val"], data["y_val"])], verbose=False)
    out["importances"] = xgb.feature_importances_
    out["feature_names"] = np.array(data["feature_names"], dtype=object)

    if not skip_ablation:
        print("\n  --- ablation: rebuilding without PageValues ---")
        abl = load_shoppers(csv, drop_page_values=True, verbose=False)
        abl["dropped_page_values"] = True
        for key in ["xgb", "transformer", "mlp", "logreg"]:
            set_seed(SEED)
            _, test_scores, _ = RUNNERS[key](abl, SEED)
            ap = average_precision_score(abl["y_test"], test_scores)
            out[f"abl_pr_{key}"] = ap
            print(f"  {PRETTY[key]:<28} PR-AUC={ap:.4f} (no PageValues)")

    np.savez_compressed(CACHE, **out)
    return out


# figures
def figure_roc(s):
    """blog_figures/roc_curves.png"""
    fig, ax = plt.subplots(figsize=(7.5, 5.5))
    for key in ORDER:
        color, dash, label = STYLE[key]
        fpr, tpr, _ = roc_curve(s["y_test"], s[f"score_{key}"])
        auc = roc_auc_score(s["y_test"], s[f"score_{key}"])
        ax.plot(fpr, tpr, color=color, linestyle=dash, linewidth=2,
                label=f"{label}  (AUC {auc:.3f})")
    ax.plot([0, 1], [0, 1], color="#bbbbbb", linestyle=(0, (2, 3)), linewidth=1.5,
            label="Random chance  (AUC 0.500)")
    ax.set_title("ROC curves — test set")
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate (recall)")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1.005)
    ax.legend(loc="lower right")
    ax.grid(color="#eeeeee", linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    save(fig, "roc_curves.png")


def figure_pr(s):
    """blog_figures/pr_curves.png"""
    fig, ax = plt.subplots(figsize=(7.5, 5.5))
    for key in ORDER:
        color, dash, label = STYLE[key]
        prec, rec, _ = precision_recall_curve(s["y_test"], s[f"score_{key}"])
        ap = average_precision_score(s["y_test"], s[f"score_{key}"])
        ax.plot(rec, prec, color=color, linestyle=dash, linewidth=2,
                label=f"{label}  (PR-AUC {ap:.3f})")
    baseline = float(np.mean(s["y_test"]))
    ax.axhline(baseline, color="#bbbbbb", linestyle=(0, (2, 3)), linewidth=1.5,
               label=f"No-skill baseline  ({baseline:.3f})")
    ax.set_title("Precision–recall curves — the metric that matters here")
    ax.set_xlabel("Recall (share of buyers caught)")
    ax.set_ylabel("Precision (share of alerts that were buyers)")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1.005)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2)
    ax.grid(color="#eeeeee", linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    save(fig, "pr_curves.png")


def figure_confusion(s):
    """blog_figures/confusion_matrices.png"""
    fig, axes = plt.subplots(2, 3, figsize=(12, 7.6))
    y = s["y_test"]
    for ax, key in zip(axes.flat, ORDER):
        preds = (s[f"score_{key}"] >= s[f"thresh_{key}"]).astype(int)
        cm = confusion_matrix(y, preds, labels=[0, 1])
        ax.imshow(cm, cmap="Blues", vmin=0, vmax=cm.max())
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{cm[i, j]:,}", ha="center", va="center",
                        fontsize=13,
                        color="white" if cm[i, j] > cm.max() * 0.55 else INK)
        ax.set_xticks([0, 1], ["No purchase", "Purchase"], fontsize=9)
        ax.set_yticks([0, 1], ["No purchase", "Purchase"], fontsize=9, rotation=90, va="center")
        ax.set_xlabel("Predicted", fontsize=9.5)
        ax.set_ylabel("Actual", fontsize=9.5)
        recall = cm[1, 1] / cm[1].sum()
        prec = cm[1, 1] / max(cm[:, 1].sum(), 1)
        ax.set_title(f"{STYLE[key][2]}\ncut-off {s[f'thresh_{key}']:.2f} · "
                     f"precision {prec:.2f} · recall {recall:.2f}",
                     fontsize=10.5)
        for spine in ax.spines.values():
            spine.set_visible(False)
    axes.flat[-1].axis("off")
    fig.suptitle("Test-set confusion matrices, each at its own validation-tuned cut-off",
                 fontsize=13.5, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    save(fig, "confusion_matrices.png")


def figure_importance(s):
    """blog_figures/xgb_feature_importance.png"""
    imp = s["importances"]
    names = list(s["feature_names"])
    top = np.argsort(imp)[-10:]
    vals, labels = imp[top], [names[i] for i in top]

    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.barh(labels, vals, color="#257de0", height=0.62)
    bars[-1].set_color("#1a5fab")  
    ax.set_title("What XGBoost actually uses (gain importance, top 10)")
    ax.set_xlabel("Share of total gain")
    ax.set_xlim(0, max(vals) * 1.2)
    ax.grid(axis="x", color="#eeeeee", linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    for bar, val in zip(bars, vals):
        ax.text(val + max(vals) * 0.015, bar.get_y() + bar.get_height() / 2,
                f"{val:.3f}", va="center", fontsize=9.5, color=INK_SOFT)
    save(fig, "xgb_feature_importance.png")


def figure_ablation(s):
    """blog_figures/pagevalues_ablation.png"""
    keys = [k for k in ["xgb", "transformer", "mlp", "logreg"] if f"abl_pr_{k}" in s]
    if not keys:
        print("  (no ablation scores cached, skipping pagevalues_ablation.png)")
        return
    full = [average_precision_score(s["y_test"], s[f"score_{k}"]) for k in keys]
    abl = [float(s[f"abl_pr_{k}"]) for k in keys]
    labels = [STYLE[k][2].split(" (")[0] for k in keys]
    x = np.arange(len(keys))
    w = 0.36

    fig, ax = plt.subplots(figsize=(8.5, 5))
    b1 = ax.bar(x - w / 2 - 0.01, full, w, label="All features", color="#257de0")
    b2 = ax.bar(x + w / 2 + 0.01, abl, w, label="PageValues removed", color="#00b894")

    baseline = float(np.mean(s["y_test"]))
    ax.axhline(baseline, color="#999999", linestyle=(0, (2, 3)), linewidth=1.5,
               label=f"No-skill baseline ({baseline:.3f})")

    for bars in (b1, b2):
        for bar in bars:
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.012,
                    f"{bar.get_height():.3f}", ha="center", fontsize=9.5, color=INK)

    ax.set_xticks(x, labels, fontsize=10)
    ax.set_ylabel("PR-AUC (test set)")
    ax.set_ylim(0, max(full) * 1.28)
    ax.set_title("One column carries half the performance")
    ax.legend(loc="upper center", ncol=3)
    ax.grid(axis="y", color="#eeeeee", linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    save(fig, "pagevalues_ablation.png")


def save(fig, name):
    path = os.path.join(OUTDIR, name)
    fig.savefig(path)
    plt.close(fig)
    print(f"  wrote {path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="online_shoppers_intention.csv")
    ap.add_argument("--reuse", action="store_true", help="redraw from cached scores")
    ap.add_argument("--skip-ablation", action="store_true")
    args = ap.parse_args()

    os.makedirs(OUTDIR, exist_ok=True)

    if args.reuse and os.path.exists(CACHE):
        print(f"Reusing cached scores from {CACHE}")
        s = dict(np.load(CACHE, allow_pickle=True))
    else:
        s = compute_scores(args.csv, args.skip_ablation)

    print("\nDrawing figures:")
    figure_roc(s)
    figure_pr(s)
    figure_confusion(s)
    figure_importance(s)
    figure_ablation(s)
    print(f"\nAll figures in ./{OUTDIR}/")


if __name__ == "__main__":
    main()
