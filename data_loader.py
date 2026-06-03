# =============================================================================
# data_loader.py — Download, parse, and preprocess Amazon Reviews dataset
# =============================================================================

import os
import gzip
import json
import logging
import requests
import numpy as np
import pandas as pd
from tqdm import tqdm
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import BertTokenizer

from config import *

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# 1. Download
# ─────────────────────────────────────────────────────────────────────────────

def download_dataset():
    """Download Amazon Electronics reviews if not already present."""
    if os.path.exists(RAW_DATA_PATH):
        logger.info("Raw data already exists — skipping download.")
        return

    logger.info(f"Downloading dataset from {DATASET_URL} ...")
    response = requests.get(DATASET_URL, stream=True)
    total = int(response.headers.get("content-length", 0))

    with open(RAW_DATA_PATH, "wb") as f, tqdm(total=total, unit="B", unit_scale=True) as bar:
        for chunk in response.iter_content(chunk_size=8192):
            f.write(chunk)
            bar.update(len(chunk))

    logger.info(f"Saved to {RAW_DATA_PATH}")


# ─────────────────────────────────────────────────────────────────────────────
# 2. Parse raw JSON-gz
# ─────────────────────────────────────────────────────────────────────────────

def parse_raw_data(max_samples=MAX_SAMPLES):
    """
    Parse gzipped JSON-lines file into a DataFrame.

    Fields extracted:
        reviewText   : raw review string
        overall      : star rating (1–5)
        helpful      : [helpful_votes, total_votes]
        asin         : product ID
        reviewerID   : user ID
        unixReviewTime: timestamp
    """
    records = []
    logger.info("Parsing raw JSON …")

    with gzip.open(RAW_DATA_PATH, "rb") as f:
        for i, line in enumerate(tqdm(f)):
            if max_samples and i >= max_samples:
                break
            try:
                obj = json.loads(line)
                text = obj.get("reviewText", "").strip()
                rating = obj.get("overall", None)
                helpful = obj.get("helpful", [0, 0])

                if not text or rating is None:
                    continue
                if len(text) < MIN_REVIEW_LEN:
                    continue

                helpful_ratio = (helpful[0] / helpful[1]) if helpful[1] > 0 else 0.0

                records.append({
                    "text": text,
                    "rating": int(rating),
                    "helpful_votes": helpful[0],
                    "total_votes": helpful[1],
                    "helpful_ratio": round(helpful_ratio, 4),
                    "asin": obj.get("asin", ""),
                    "reviewer_id": obj.get("reviewerID", ""),
                    "timestamp": obj.get("unixReviewTime", 0),
                })
            except (json.JSONDecodeError, KeyError):
                continue

    df = pd.DataFrame(records)
    logger.info(f"Parsed {len(df):,} valid reviews.")
    return df


# ─────────────────────────────────────────────────────────────────────────────
# 3. Preprocess
# ─────────────────────────────────────────────────────────────────────────────

def preprocess(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean text and assign sentiment labels.

    Sentiment mapping:
        1–2 stars  →  Negative (0)
        3 stars    →  Neutral  (1)
        4–5 stars  →  Positive (2)
    """
    # Map star rating to sentiment label
    df["label"] = df["rating"].map(RATING_TO_LABEL)
    df = df.dropna(subset=["label"])
    df["label"] = df["label"].astype(int)

    # Basic text cleaning
    df["text"] = (
        df["text"]
        .str.replace(r"<[^>]+>", " ", regex=True)   # strip HTML tags
        .str.replace(r"[^\w\s\.\,\!\?]", " ", regex=True)
        .str.replace(r"\s+", " ", regex=True)
        .str.strip()
    )

    # Remove reviews that became too short after cleaning
    df = df[df["text"].str.len() >= MIN_REVIEW_LEN].reset_index(drop=True)

    # Log class distribution
    dist = df["label"].value_counts().sort_index()
    for idx, name in enumerate(LABEL_NAMES):
        logger.info(f"  {name:10s}: {dist.get(idx, 0):>8,}")

    return df


# ─────────────────────────────────────────────────────────────────────────────
# 4. Split
# ─────────────────────────────────────────────────────────────────────────────

def split_data(df: pd.DataFrame):
    """Stratified train / val / test split."""
    train_df, temp_df = train_test_split(
        df, test_size=(VAL_RATIO + TEST_RATIO),
        stratify=df["label"], random_state=RANDOM_SEED
    )
    val_df, test_df = train_test_split(
        temp_df, test_size=TEST_RATIO / (VAL_RATIO + TEST_RATIO),
        stratify=temp_df["label"], random_state=RANDOM_SEED
    )

    logger.info(f"Train: {len(train_df):,}  Val: {len(val_df):,}  Test: {len(test_df):,}")
    return train_df.reset_index(drop=True), val_df.reset_index(drop=True), test_df.reset_index(drop=True)


# ─────────────────────────────────────────────────────────────────────────────
# 5. PyTorch Dataset
# ─────────────────────────────────────────────────────────────────────────────

class ReviewDataset(Dataset):
    """
    Tokenises review text with BERT tokenizer and returns:
        input_ids       : (seq_len,)
        attention_mask  : (seq_len,)
        label           : scalar int
        helpful_ratio   : scalar float  (used by fuzzy system)
        asin            : str           (product identifier)
        reviewer_id     : str
    """

    def __init__(self, df: pd.DataFrame, tokenizer: BertTokenizer, max_len: int = BERT_MAX_LEN):
        self.df        = df.reset_index(drop=True)
        self.tokenizer = tokenizer
        self.max_len   = max_len

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row  = self.df.iloc[idx]
        text = str(row["text"])

        encoding = self.tokenizer(
            text,
            max_length=self.max_len,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )

        return {
            "input_ids":      encoding["input_ids"].squeeze(0),        # (max_len,)
            "attention_mask": encoding["attention_mask"].squeeze(0),   # (max_len,)
            "label":          torch.tensor(row["label"], dtype=torch.long),
            "helpful_ratio":  torch.tensor(row["helpful_ratio"], dtype=torch.float),
            "asin":           row["asin"],
            "reviewer_id":    row["reviewer_id"],
        }


# ─────────────────────────────────────────────────────────────────────────────
# 6. DataLoaders factory
# ─────────────────────────────────────────────────────────────────────────────

def get_dataloaders(train_df, val_df, test_df):
    tokenizer = BertTokenizer.from_pretrained(BERT_MODEL_NAME)

    train_ds = ReviewDataset(train_df, tokenizer)
    val_ds   = ReviewDataset(val_df,   tokenizer)
    test_ds  = ReviewDataset(test_df,  tokenizer)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,  num_workers=2, pin_memory=True)
    val_loader   = DataLoader(val_ds,   batch_size=BATCH_SIZE, shuffle=False, num_workers=2, pin_memory=True)
    test_loader  = DataLoader(test_ds,  batch_size=BATCH_SIZE, shuffle=False, num_workers=2, pin_memory=True)

    return train_loader, val_loader, test_loader, tokenizer


# ─────────────────────────────────────────────────────────────────────────────
# 7. Full pipeline helper
# ─────────────────────────────────────────────────────────────────────────────

def prepare_data():
    """End-to-end: download → parse → preprocess → split → save."""
    if os.path.exists(PROCESSED_PATH):
        logger.info("Processed data found — loading from cache.")
        df = pd.read_csv(PROCESSED_PATH)
    else:
        download_dataset()
        df = parse_raw_data()
        df = preprocess(df)
        df.to_csv(PROCESSED_PATH, index=False)
        logger.info(f"Saved processed data → {PROCESSED_PATH}")

    train_df, val_df, test_df = split_data(df)
    return train_df, val_df, test_df, df
