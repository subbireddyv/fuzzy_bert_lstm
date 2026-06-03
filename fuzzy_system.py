# =============================================================================
# fuzzy_system.py — Mamdani Fuzzy Inference System for recommendation scoring
# =============================================================================
"""
Fuzzy Logic rationale (paper section):

    The BERT-LSTM model outputs crisp class probabilities. However, sentiment
    is inherently graduated — a review may be "mostly positive with some
    reservations." Pure argmax discards this nuance.

    We design a Mamdani FIS with two input variables:
        1. sentiment_score  : P(Positive) from softmax (0 → 1)
        2. helpfulness_ratio: helpful_votes / total_votes (0 → 1)

    And one output variable:
        recommendation_score : 0 → 10

    Membership functions (triangular / trapezoidal) map crisp inputs to fuzzy
    sets. A rule base combines them. Centroid defuzzification converts the
    aggregated output to a single score used to rank items.

    This approach:
        - Handles uncertainty and partial truth naturally
        - Incorporates review credibility (helpfulness) alongside sentiment
        - Produces interpretable, explainable recommendation scores
        - Aligns with research on fuzzy recommender systems (Yager 2003,
          Isinkaye et al. 2015)
"""

import numpy as np
import skfuzzy as fuzz
from skfuzzy import control as ctrl
import logging

from config import *

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# 1. Universe of discourse
# ─────────────────────────────────────────────────────────────────────────────

def _build_universes():
    sentiment_universe    = np.linspace(0.0, 1.0, 200)
    helpfulness_universe  = np.linspace(0.0, 1.0, 200)
    recommendation_universe = np.linspace(0.0, 10.0, 200)
    return sentiment_universe, helpfulness_universe, recommendation_universe


# ─────────────────────────────────────────────────────────────────────────────
# 2. Antecedent / Consequent variables & membership functions
# ─────────────────────────────────────────────────────────────────────────────

def build_fuzzy_system():
    """
    Construct and return a compiled skfuzzy ControlSystemSimulation.

    Membership functions:
        sentiment_score  → {low, medium, high}  (triangular)
        helpfulness_ratio→ {low, medium, high}  (triangular)
        recommendation   → {poor, fair, good, excellent}  (triangular)

    Rule base (9 rules):
        R1:  sentiment=high  AND helpfulness=high  → excellent
        R2:  sentiment=high  AND helpfulness=med   → good
        R3:  sentiment=high  AND helpfulness=low   → good
        R4:  sentiment=med   AND helpfulness=high  → good
        R5:  sentiment=med   AND helpfulness=med   → fair
        R6:  sentiment=med   AND helpfulness=low   → fair
        R7:  sentiment=low   AND helpfulness=high  → fair
        R8:  sentiment=low   AND helpfulness=med   → poor
        R9:  sentiment=low   AND helpfulness=low   → poor
    """
    su, hu, ru = _build_universes()

    # ── Antecedents ────────────────────────────────────────────────────────
    sentiment    = ctrl.Antecedent(su, "sentiment_score")
    helpfulness  = ctrl.Antecedent(hu, "helpfulness_ratio")

    # ── Consequent ─────────────────────────────────────────────────────────
    recommendation = ctrl.Consequent(ru, "recommendation_score")
    recommendation.defuzzify_method = "centroid"

    # ── Membership functions: sentiment ────────────────────────────────────
    sentiment["low"]    = fuzz.trimf(su, [0.0,  0.0,  0.5])
    sentiment["medium"] = fuzz.trimf(su, [0.2,  0.5,  0.8])
    sentiment["high"]   = fuzz.trimf(su, [0.5,  1.0,  1.0])

    # ── Membership functions: helpfulness ──────────────────────────────────
    helpfulness["low"]    = fuzz.trimf(hu, [0.0, 0.0, 0.5])
    helpfulness["medium"] = fuzz.trimf(hu, [0.2, 0.5, 0.8])
    helpfulness["high"]   = fuzz.trimf(hu, [0.5, 1.0, 1.0])

    # ── Membership functions: recommendation ───────────────────────────────
    recommendation["poor"]      = fuzz.trimf(ru, [0.0, 0.0,  3.5])
    recommendation["fair"]      = fuzz.trimf(ru, [2.0, 4.5,  6.5])
    recommendation["good"]      = fuzz.trimf(ru, [5.0, 7.0,  8.5])
    recommendation["excellent"] = fuzz.trimf(ru, [7.5, 10.0, 10.0])

    # ── Rule base ──────────────────────────────────────────────────────────
    rules = [
        ctrl.Rule(sentiment["high"]   & helpfulness["high"],   recommendation["excellent"]),
        ctrl.Rule(sentiment["high"]   & helpfulness["medium"],  recommendation["good"]),
        ctrl.Rule(sentiment["high"]   & helpfulness["low"],     recommendation["good"]),
        ctrl.Rule(sentiment["medium"] & helpfulness["high"],    recommendation["good"]),
        ctrl.Rule(sentiment["medium"] & helpfulness["medium"],  recommendation["fair"]),
        ctrl.Rule(sentiment["medium"] & helpfulness["low"],     recommendation["fair"]),
        ctrl.Rule(sentiment["low"]    & helpfulness["high"],    recommendation["fair"]),
        ctrl.Rule(sentiment["low"]    & helpfulness["medium"],  recommendation["poor"]),
        ctrl.Rule(sentiment["low"]    & helpfulness["low"],     recommendation["poor"]),
    ]

    system     = ctrl.ControlSystem(rules)
    simulation = ctrl.ControlSystemSimulation(system)

    logger.info("Fuzzy Inference System built — 9 Mamdani rules, centroid defuzzification.")
    return simulation


# ─────────────────────────────────────────────────────────────────────────────
# 3. Scoring interface
# ─────────────────────────────────────────────────────────────────────────────

class FuzzyRecommendationScorer:
    """
    Wraps the skfuzzy simulation for batch scoring.

    Usage:
        scorer = FuzzyRecommendationScorer()
        scores = scorer.score_batch(sentiment_probs, helpfulness_ratios)
    """

    def __init__(self):
        self.sim = build_fuzzy_system()

    def score_single(self, sentiment_prob: float, helpfulness_ratio: float) -> float:
        """
        Args:
            sentiment_prob    : P(Positive) from model softmax, in [0, 1]
            helpfulness_ratio : helpful_votes / total_votes, in [0, 1]

        Returns:
            recommendation_score : float in [0, 10]
        """
        # Clip to valid range to avoid boundary errors
        self.sim.input["sentiment_score"]    = float(np.clip(sentiment_prob,   0.001, 0.999))
        self.sim.input["helpfulness_ratio"]  = float(np.clip(helpfulness_ratio, 0.001, 0.999))

        try:
            self.sim.compute()
            return float(self.sim.output["recommendation_score"])
        except Exception:
            # Fallback: linear blend if fuzzy compute fails (edge case)
            return float(5.0 * sentiment_prob + 5.0 * helpfulness_ratio) / 2

    def score_batch(
        self,
        sentiment_probs:     np.ndarray,   # (N,) P(Positive)
        helpfulness_ratios:  np.ndarray,   # (N,)
    ) -> np.ndarray:
        """
        Vectorised batch scoring.

        Returns:
            scores : (N,) float array in [0, 10]
        """
        scores = np.zeros(len(sentiment_probs))
        for i, (sp, hr) in enumerate(zip(sentiment_probs, helpfulness_ratios)):
            scores[i] = self.score_single(sp, hr)
        return scores


# ─────────────────────────────────────────────────────────────────────────────
# 4. Fuzzy label from score (for interpretability)
# ─────────────────────────────────────────────────────────────────────────────

def fuzzy_label(score: float) -> str:
    """Map defuzzified score to human-readable recommendation tier."""
    if score < FUZZY_LOW_THRESH:
        return "Not Recommended"
    elif score < FUZZY_MED_THRESH:
        return "Neutral / Consider"
    else:
        return "Recommended"
