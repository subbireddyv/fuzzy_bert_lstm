# =============================================================================
# config.py — Central configuration for all hyperparameters and paths
# =============================================================================

import os

# ── Paths ─────────────────────────────────────────────────────────────────────
BASE_DIR        = os.path.dirname(os.path.abspath(__file__))
DATA_DIR        = os.path.join(BASE_DIR, "data")
MODEL_DIR       = os.path.join(BASE_DIR, "models")
RESULTS_DIR     = os.path.join(BASE_DIR, "results")
LOG_DIR         = os.path.join(BASE_DIR, "logs")

for d in [DATA_DIR, MODEL_DIR, RESULTS_DIR, LOG_DIR]:
    os.makedirs(d, exist_ok=True)

# ── Dataset ───────────────────────────────────────────────────────────────────
# Amazon Reviews (5-core Electronics subset — ~1.7M reviews, manageable size)
DATASET_URL     = "https://snap.stanford.edu/data/amazon/productGraph/categoryFiles/reviews_Electronics_5.json.gz"
RAW_DATA_PATH   = os.path.join(DATA_DIR, "reviews_electronics.json.gz")
PROCESSED_PATH  = os.path.join(DATA_DIR, "processed.csv")

MAX_SAMPLES     = 100_000        # cap for faster iteration; set None for full
MIN_REVIEW_LEN  = 20             # characters — filter very short reviews
MAX_REVIEW_LEN  = 512            # BERT hard limit (tokens); text truncated there

# ── Label mapping (star rating → sentiment) ───────────────────────────────────
# 1–2 stars → Negative (0), 3 stars → Neutral (1), 4–5 stars → Positive (2)
RATING_TO_LABEL = {1: 0, 2: 0, 3: 1, 4: 2, 5: 2}
LABEL_NAMES     = ["Negative", "Neutral", "Positive"]
NUM_CLASSES     = 3

# ── BERT ──────────────────────────────────────────────────────────────────────
BERT_MODEL_NAME = "bert-base-uncased"
BERT_MAX_LEN    = 128            # token length (trade-off: accuracy vs speed)
BERT_BATCH_SIZE = 32             # for embedding extraction
FREEZE_BERT     = True           # True = only train LSTM head (faster, less GPU)

# ── LSTM ──────────────────────────────────────────────────────────────────────
LSTM_HIDDEN_SIZE    = 256
LSTM_NUM_LAYERS     = 2
LSTM_DROPOUT        = 0.3
LSTM_BIDIRECTIONAL  = True

# ── Training ──────────────────────────────────────────────────────────────────
TRAIN_RATIO     = 0.70
VAL_RATIO       = 0.15
TEST_RATIO      = 0.15
RANDOM_SEED     = 42

EPOCHS          = 10
LEARNING_RATE   = 2e-4
WEIGHT_DECAY    = 1e-5
BATCH_SIZE      = 64
PATIENCE        = 3              # early stopping patience

# ── Fuzzy Inference System ────────────────────────────────────────────────────
# Membership function universe ranges
SENTIMENT_SCORE_RANGE   = (0.0, 1.0)   # probability from softmax
HELPFULNESS_RANGE       = (0.0, 1.0)   # helpfulness votes ratio
RECOMMENDATION_RANGE    = (0, 10)      # final recommendation score

# Fuzzy output thresholds for binning recommendations
FUZZY_LOW_THRESH    = 3.5
FUZZY_MED_THRESH    = 6.5

# ── Evaluation ────────────────────────────────────────────────────────────────
TOP_K = [5, 10, 20]             # for Precision@K, Recall@K, NDCG@K
