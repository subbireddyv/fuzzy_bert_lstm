# =============================================================================
# main.py — Orchestrates the full pipeline
# =============================================================================

import os
import logging
import argparse
import numpy as np
import torch

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler(os.path.join("logs", "run.log")),
    ],
)
logger = logging.getLogger(__name__)


def parse_args():
    p = argparse.ArgumentParser(description="Fuzzy Recommendation via BERT + LSTM")
    p.add_argument("--mode",    choices=["train", "eval", "full"], default="full",
                   help="train: train only | eval: eval only | full: train+eval")
    p.add_argument("--variant", choices=["cls", "token"], default="cls",
                   help="cls: [CLS]-level LSTM | token: token-level LSTM (ablation)")
    p.add_argument("--top_k",  type=int, default=10, help="K for recommendation metrics")
    return p.parse_args()


def run_full_pipeline(args):
    from data_loader import prepare_data, get_dataloaders
    from train import train, load_best_model, get_device
    from evaluate import (
        evaluate_sentiment, evaluate_recommendations,
        plot_confusion_matrix, plot_training_history,
        plot_fuzzy_score_distribution, plot_recommendation_metrics,
        save_results,
    )
    from recommender import build_interaction_matrix, recommendation_report

    # ── 1. Data ───────────────────────────────────────────────────────────
    logger.info("\n" + "═"*60)
    logger.info("  STEP 1 — Data preparation")
    logger.info("═"*60)
    train_df, val_df, test_df, full_df = prepare_data()
    train_loader, val_loader, test_loader, tokenizer = get_dataloaders(train_df, val_df, test_df)

    # ── 2. Train ──────────────────────────────────────────────────────────
    if args.mode in ("train", "full"):
        logger.info("\n" + "═"*60)
        logger.info(f"  STEP 2 — Training  (variant={args.variant})")
        logger.info("═"*60)
        model, history, ckpt_path = train(train_loader, val_loader, train_df, args.variant)
        plot_training_history(history)

    # ── 3. Evaluation ─────────────────────────────────────────────────────
    if args.mode in ("eval", "full"):
        logger.info("\n" + "═"*60)
        logger.info("  STEP 3 — Evaluation")
        logger.info("═"*60)

        model, device = load_best_model(args.variant)
        model.eval()

        # Collect test predictions
        all_probs, all_labels, all_helpful = [], [], []

        with torch.no_grad():
            for batch in test_loader:
                input_ids      = batch["input_ids"].to(device)
                attention_mask = batch["attention_mask"].to(device)
                _, probs = model(input_ids, attention_mask)

                all_probs.append(probs.cpu().numpy())
                all_labels.append(batch["label"].numpy())
                all_helpful.append(batch["helpful_ratio"].numpy())

        pred_probs  = np.concatenate(all_probs,   axis=0)   # (N, 3)
        true_labels = np.concatenate(all_labels,  axis=0)   # (N,)
        help_ratios = np.concatenate(all_helpful, axis=0)   # (N,)

        # 3a. Sentiment metrics
        logger.info("\n  [Sentiment Classification Metrics]")
        sentiment_metrics = evaluate_sentiment(true_labels, pred_probs)
        plot_confusion_matrix(true_labels, pred_probs)

        # 3b. Fuzzy scoring & recommendation
        from recommender import build_interaction_matrix, recommendation_report
        enriched_df = build_interaction_matrix(test_df, pred_probs, help_ratios)
        plot_fuzzy_score_distribution(enriched_df)

        logger.info("\n  [Recommendation Metrics]")
        rec_metrics = evaluate_recommendations(enriched_df, TOP_K)
        plot_recommendation_metrics(rec_metrics)

        # 3c. Sample recommendations
        recommendation_report(enriched_df, top_k=args.top_k)

        # 3d. Save
        if args.mode == "full":
            save_results(sentiment_metrics, rec_metrics, history)
        else:
            save_results(sentiment_metrics, rec_metrics, {"train_loss":[], "val_loss":[], "val_acc":[]})

    logger.info("\n✓ Pipeline complete. Results in ./results/")


if __name__ == "__main__":
    # Ensure logs dir exists before logging
    os.makedirs("logs", exist_ok=True)

    args = parse_args()
    logger.info(f"Mode: {args.mode}  |  Variant: {args.variant}")

    from config import TOP_K
    run_full_pipeline(args)
