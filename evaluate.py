# =============================================================================
# evaluate.py — Comprehensive evaluation: sentiment + recommendation metrics
# =============================================================================

import os
import logging
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")   # non-interactive backend for server environments
import seaborn as sns

from sklearn.metrics import (
    classification_report, confusion_matrix,
    roc_auc_score, f1_score, accuracy_score,
    precision_recall_curve, roc_curve,
)

from config import *
from recommender import get_ground_truth, generate_user_recommendations

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# 1. Sentiment classification metrics
# ─────────────────────────────────────────────────────────────────────────────

def evaluate_sentiment(true_labels: np.ndarray, pred_probs: np.ndarray) -> dict:
    """
    Args:
        true_labels : (N,) int  0/1/2
        pred_probs  : (N, 3) float softmax

    Returns:
        metrics dict
    """
    pred_labels = pred_probs.argmax(axis=1)

    acc     = accuracy_score(true_labels, pred_labels)
    f1_mac  = f1_score(true_labels, pred_labels, average="macro")
    f1_wei  = f1_score(true_labels, pred_labels, average="weighted")

    # AUC-ROC (one-vs-rest, macro)
    try:
        auc = roc_auc_score(true_labels, pred_probs, multi_class="ovr", average="macro")
    except Exception:
        auc = float("nan")

    report = classification_report(
        true_labels, pred_labels,
        target_names=LABEL_NAMES, digits=4, output_dict=True
    )

    metrics = {
        "accuracy"        : round(acc,    4),
        "f1_macro"        : round(f1_mac, 4),
        "f1_weighted"     : round(f1_wei, 4),
        "auc_roc_macro"   : round(auc,    4),
        "classification_report": report,
    }

    logger.info(f"\n  Accuracy : {acc:.4f}")
    logger.info(f"  F1 Macro : {f1_mac:.4f}")
    logger.info(f"  F1 Weighted: {f1_wei:.4f}")
    logger.info(f"  AUC-ROC  : {auc:.4f}")
    logger.info("\n" + classification_report(true_labels, pred_labels, target_names=LABEL_NAMES, digits=4))

    return metrics


# ─────────────────────────────────────────────────────────────────────────────
# 2. Recommendation metrics
# ─────────────────────────────────────────────────────────────────────────────

def precision_at_k(recommended: list, relevant: set, k: int) -> float:
    top_k = recommended[:k]
    return len(set(top_k) & relevant) / k if k > 0 else 0.0


def recall_at_k(recommended: list, relevant: set, k: int) -> float:
    top_k = recommended[:k]
    return len(set(top_k) & relevant) / len(relevant) if relevant else 0.0


def ndcg_at_k(recommended: list, relevant: set, k: int) -> float:
    top_k = recommended[:k]
    dcg   = sum(1.0 / np.log2(i + 2) for i, item in enumerate(top_k) if item in relevant)
    ideal = sum(1.0 / np.log2(i + 2) for i in range(min(len(relevant), k)))
    return dcg / ideal if ideal > 0 else 0.0


def average_precision(recommended: list, relevant: set) -> float:
    hits, score = 0, 0.0
    for i, item in enumerate(recommended, 1):
        if item in relevant:
            hits  += 1
            score += hits / i
    return score / len(relevant) if relevant else 0.0


def evaluate_recommendations(enriched_df: pd.DataFrame, top_k_list=TOP_K) -> dict:
    """
    Evaluate recommendation quality.

    Returns:
        dict with Precision@K, Recall@K, NDCG@K, MAP for each K
    """
    ground_truth  = get_ground_truth(enriched_df, min_rating=4)
    recommendations = generate_user_recommendations(enriched_df, top_k=max(top_k_list))

    results = {k: {"precision": [], "recall": [], "ndcg": [], "ap": []} for k in top_k_list}

    for user_id, recs in recommendations.items():
        relevant = ground_truth.get(user_id, set())
        if not relevant:
            continue
        rec_items = [r[0] for r in recs]

        for k in top_k_list:
            results[k]["precision"].append(precision_at_k(rec_items, relevant, k))
            results[k]["recall"].append(recall_at_k(rec_items, relevant, k))
            results[k]["ndcg"].append(ndcg_at_k(rec_items, relevant, k))
            results[k]["ap"].append(average_precision(rec_items, relevant))

    summary = {}
    for k in top_k_list:
        p   = np.mean(results[k]["precision"])
        r   = np.mean(results[k]["recall"])
        n   = np.mean(results[k]["ndcg"])
        ap  = np.mean(results[k]["ap"])
        summary[k] = {"P@K": round(p,4), "R@K": round(r,4), "NDCG@K": round(n,4), "MAP": round(ap,4)}
        logger.info(f"  K={k:>2}: P@K={p:.4f}  R@K={r:.4f}  NDCG@K={n:.4f}  MAP={ap:.4f}")

    return summary


# ─────────────────────────────────────────────────────────────────────────────
# 3. Plots
# ─────────────────────────────────────────────────────────────────────────────

def plot_confusion_matrix(true_labels, pred_probs, save_path=None):
    pred_labels = pred_probs.argmax(axis=1)
    cm = confusion_matrix(true_labels, pred_labels)
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    for ax, data, title, fmt in zip(
        axes,
        [cm, cm_norm],
        ["Confusion Matrix (counts)", "Confusion Matrix (normalised)"],
        ["d", ".2f"],
    ):
        sns.heatmap(data, annot=True, fmt=fmt, cmap="Blues",
                    xticklabels=LABEL_NAMES, yticklabels=LABEL_NAMES, ax=ax)
        ax.set_xlabel("Predicted"); ax.set_ylabel("True"); ax.set_title(title)

    plt.tight_layout()
    path = save_path or os.path.join(RESULTS_DIR, "confusion_matrix.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info(f"Confusion matrix → {path}")


def plot_training_history(history: dict, save_path=None):
    epochs = range(1, len(history["train_loss"]) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    axes[0].plot(epochs, history["train_loss"], "b-o", label="Train")
    axes[0].plot(epochs, history["val_loss"],   "r-o", label="Val")
    axes[0].set_title("Loss"); axes[0].set_xlabel("Epoch"); axes[0].legend()

    axes[1].plot(epochs, history["train_acc"], "b-o", label="Train")
    axes[1].plot(epochs, history["val_acc"],   "r-o", label="Val")
    axes[1].set_title("Accuracy"); axes[1].set_xlabel("Epoch"); axes[1].legend()

    plt.tight_layout()
    path = save_path or os.path.join(RESULTS_DIR, "training_history.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info(f"Training history → {path}")


def plot_fuzzy_score_distribution(enriched_df: pd.DataFrame, save_path=None):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    axes[0].hist(enriched_df["fuzzy_score"], bins=50, color="steelblue", edgecolor="white")
    axes[0].set_title("Fuzzy Recommendation Score Distribution")
    axes[0].set_xlabel("Score (0–10)"); axes[0].set_ylabel("Count")
    axes[0].axvline(FUZZY_LOW_THRESH, color="red",    linestyle="--", label="Low/Mid boundary")
    axes[0].axvline(FUZZY_MED_THRESH, color="orange", linestyle="--", label="Mid/High boundary")
    axes[0].legend()

    label_counts = enriched_df["fuzzy_label"].value_counts()
    axes[1].pie(label_counts.values, labels=label_counts.index,
                autopct="%1.1f%%", colors=["#e74c3c", "#f39c12", "#2ecc71"])
    axes[1].set_title("Recommendation Tier Distribution")

    plt.tight_layout()
    path = save_path or os.path.join(RESULTS_DIR, "fuzzy_distribution.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info(f"Fuzzy distribution → {path}")


def plot_recommendation_metrics(rec_metrics: dict, save_path=None):
    ks      = sorted(rec_metrics.keys())
    metrics = ["P@K", "R@K", "NDCG@K", "MAP"]
    colors  = ["#3498db", "#2ecc71", "#e74c3c", "#9b59b6"]

    fig, ax = plt.subplots(figsize=(10, 6))
    x = np.arange(len(ks))
    width = 0.2

    for i, (metric, color) in enumerate(zip(metrics, colors)):
        vals = [rec_metrics[k][metric] for k in ks]
        ax.bar(x + i * width, vals, width, label=metric, color=color, alpha=0.85)

    ax.set_xticks(x + width * 1.5)
    ax.set_xticklabels([f"K={k}" for k in ks])
    ax.set_ylabel("Score"); ax.set_title("Recommendation Metrics @ K")
    ax.legend(); ax.set_ylim(0, 1)

    plt.tight_layout()
    path = save_path or os.path.join(RESULTS_DIR, "recommendation_metrics.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info(f"Recommendation metrics → {path}")


# ─────────────────────────────────────────────────────────────────────────────
# 4. Save results
# ─────────────────────────────────────────────────────────────────────────────

def save_results(sentiment_metrics, rec_metrics, history):
    import json
    out = {
        "sentiment_metrics": {k: v for k, v in sentiment_metrics.items() if k != "classification_report"},
        "recommendation_metrics": rec_metrics,
        "training_epochs": len(history["train_loss"]),
        "best_val_acc": max(history["val_acc"]),
        "best_val_loss": min(history["val_loss"]),
    }
    path = os.path.join(RESULTS_DIR, "results_summary.json")
    with open(path, "w") as f:
        json.dump(out, f, indent=2)
    logger.info(f"Results saved → {path}")
