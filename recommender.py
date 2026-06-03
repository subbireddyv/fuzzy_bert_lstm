# =============================================================================
# recommender.py — Fuzzy-scored product recommendation engine
# =============================================================================
"""
Recommendation pipeline:

    For a given user:
        1. Collect all reviews from the test set for unseen products
        2. Run BERT-LSTM to get sentiment probabilities per review
        3. Pass P(Positive) + helpfulness_ratio through the FIS → score ∈ [0,10]
        4. Aggregate per-product scores (mean over all reviews)
        5. Rank products by aggregated score → Top-K list

    For evaluation:
        Ground truth = products the user rated 4+ stars (positive interaction)
        Metrics: Precision@K, Recall@K, NDCG@K, MAP
"""

import logging
import numpy as np
import pandas as pd
from collections import defaultdict
from typing import Dict, List, Tuple

from fuzzy_system import FuzzyRecommendationScorer, fuzzy_label
from config import *

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# 1. Build user→product interaction matrix from predictions
# ─────────────────────────────────────────────────────────────────────────────

def build_interaction_matrix(
    df: pd.DataFrame,
    sentiment_probs: np.ndarray,     # (N, 3) — full softmax output
    helpfulness_ratios: np.ndarray,  # (N,)
) -> pd.DataFrame:
    """
    Attach fuzzy recommendation scores to the dataframe and return enriched df.

    Args:
        df                  : test split DataFrame (must have asin, reviewer_id, label, rating)
        sentiment_probs     : (N, 3) softmax probs [neg, neu, pos]
        helpfulness_ratios  : (N,) float

    Returns:
        df with new columns: pos_prob, fuzzy_score, fuzzy_label, pred_label
    """
    scorer = FuzzyRecommendationScorer()

    pos_prob = sentiment_probs[:, 2]   # P(Positive)
    pred_labels = sentiment_probs.argmax(axis=1)

    logger.info("Running fuzzy scoring on test set …")
    fuzzy_scores = scorer.score_batch(pos_prob, helpfulness_ratios)

    df = df.copy()
    df["pos_prob"]    = pos_prob
    df["fuzzy_score"] = fuzzy_scores
    df["fuzzy_label"] = [fuzzy_label(s) for s in fuzzy_scores]
    df["pred_label"]  = pred_labels

    return df


# ─────────────────────────────────────────────────────────────────────────────
# 2. Aggregate per-product scores
# ─────────────────────────────────────────────────────────────────────────────

def aggregate_product_scores(df: pd.DataFrame) -> pd.DataFrame:
    """
    Average fuzzy_score per product (asin).

    Returns:
        product_df : DataFrame with columns [asin, mean_score, review_count,
                                              mean_pos_prob, mean_rating]
    """
    agg = df.groupby("asin").agg(
        mean_score    = ("fuzzy_score", "mean"),
        review_count  = ("fuzzy_score", "count"),
        mean_pos_prob = ("pos_prob", "mean"),
        mean_rating   = ("rating", "mean"),
    ).reset_index()

    agg = agg.sort_values("mean_score", ascending=False).reset_index(drop=True)
    return agg


# ─────────────────────────────────────────────────────────────────────────────
# 3. Per-user Top-K recommendations
# ─────────────────────────────────────────────────────────────────────────────

def generate_user_recommendations(
    df: pd.DataFrame,
    top_k: int = 10,
) -> Dict[str, List[Tuple[str, float]]]:
    """
    For each user, recommend top-K products they haven't reviewed yet,
    ranked by aggregated fuzzy score across all reviews.

    Returns:
        recommendations : {reviewer_id: [(asin, score), …]}
    """
    # Products each user has already interacted with
    user_seen = df.groupby("reviewer_id")["asin"].apply(set).to_dict()

    # Global product score table
    product_scores = (
        df.groupby("asin")["fuzzy_score"]
        .mean()
        .sort_values(ascending=False)
    )

    recommendations = {}
    for user_id, seen in user_seen.items():
        unseen = product_scores[~product_scores.index.isin(seen)]
        top    = unseen.head(top_k)
        recommendations[user_id] = list(zip(top.index.tolist(), top.values.tolist()))

    logger.info(f"Generated recommendations for {len(recommendations):,} users (Top-{top_k}).")
    return recommendations


# ─────────────────────────────────────────────────────────────────────────────
# 4. Ground-truth positive interactions
# ─────────────────────────────────────────────────────────────────────────────

def get_ground_truth(df: pd.DataFrame, min_rating: int = 4) -> Dict[str, set]:
    """
    Ground truth = products user rated ≥ min_rating (positive signal).

    Returns:
        {reviewer_id: {asin, …}}
    """
    positive = df[df["rating"] >= min_rating]
    return positive.groupby("reviewer_id")["asin"].apply(set).to_dict()


# ─────────────────────────────────────────────────────────────────────────────
# 5. Recommendation report
# ─────────────────────────────────────────────────────────────────────────────

def recommendation_report(
    enriched_df: pd.DataFrame,
    top_k: int = 10,
    sample_users: int = 5,
) -> pd.DataFrame:
    """
    Print a formatted sample recommendation report.

    Returns product-level aggregated dataframe.
    """
    product_df = aggregate_product_scores(enriched_df)

    print("\n" + "═" * 60)
    print(f"  TOP {top_k} RECOMMENDED PRODUCTS (by Fuzzy Score)")
    print("═" * 60)
    print(product_df.head(top_k).to_string(index=False))

    recs = generate_user_recommendations(enriched_df, top_k=top_k)

    sample_ids = list(recs.keys())[:sample_users]
    print(f"\n{'─'*60}")
    print(f"  SAMPLE USER RECOMMENDATIONS (Top-{top_k})")
    print(f"{'─'*60}")
    for uid in sample_ids:
        print(f"\n  User: {uid}")
        for rank, (asin, score) in enumerate(recs[uid], 1):
            label = fuzzy_label(score)
            print(f"    {rank:>2}. {asin}  score={score:.2f}  [{label}]")

    return product_df
