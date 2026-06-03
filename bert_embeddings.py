# =============================================================================
# bert_embeddings.py — Extract contextual embeddings from BERT
# =============================================================================
"""
Architecture note (for paper methodology section):
    We use bert-base-uncased as a frozen feature extractor.
    The [CLS] token representation from the final hidden layer is used as the
    sentence-level embedding (dim=768) and passed to the LSTM classifier.

    Why freeze BERT?
        - Reduces trainable parameters significantly
        - Prevents catastrophic forgetting on a domain-shifted corpus
        - Allows us to focus the LSTM head on task-specific learning
        - Still captures rich contextual semantics learned from BookCorpus + Wikipedia
"""

import os
import logging
import numpy as np
import torch
import torch.nn as nn
from transformers import BertModel, BertTokenizer
from tqdm import tqdm

from config import *

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# BertFeatureExtractor — wraps HuggingFace BertModel
# ─────────────────────────────────────────────────────────────────────────────

class BertFeatureExtractor(nn.Module):
    """
    Wraps bert-base-uncased for embedding extraction.

    Forward pass returns:
        cls_output  : (batch, 768)   — [CLS] token final hidden state
        all_hidden  : tuple of 13 tensors, each (batch, seq_len, 768)
                      useful if we want multi-layer pooling in future experiments
    """

    def __init__(self, model_name: str = BERT_MODEL_NAME, freeze: bool = FREEZE_BERT):
        super().__init__()
        self.bert = BertModel.from_pretrained(model_name, output_hidden_states=True)

        if freeze:
            for param in self.bert.parameters():
                param.requires_grad = False
            logger.info("BERT parameters frozen — acting as static feature extractor.")
        else:
            logger.info("BERT parameters unfrozen — fine-tuning enabled.")

    def forward(self, input_ids, attention_mask):
        """
        Args:
            input_ids      : (batch, seq_len) LongTensor
            attention_mask : (batch, seq_len) LongTensor

        Returns:
            cls_output : (batch, 768)
            all_hidden : tuple[13 × (batch, seq_len, 768)]
        """
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)

        # outputs.last_hidden_state : (batch, seq_len, 768)
        # outputs.hidden_states     : tuple of 13 tensors (embedding + 12 layers)
        cls_output = outputs.last_hidden_state[:, 0, :]   # [CLS] token
        all_hidden  = outputs.hidden_states

        return cls_output, all_hidden


# ─────────────────────────────────────────────────────────────────────────────
# Pooling strategies (optional, for ablation study)
# ─────────────────────────────────────────────────────────────────────────────

def mean_pool(last_hidden_state: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    """
    Mean-pool all non-padding tokens.
    Often outperforms CLS pooling on sentence similarity tasks.

    Args:
        last_hidden_state : (batch, seq_len, 768)
        attention_mask    : (batch, seq_len)

    Returns:
        pooled : (batch, 768)
    """
    mask_expanded = attention_mask.unsqueeze(-1).float()          # (batch, seq, 1)
    sum_hidden    = (last_hidden_state * mask_expanded).sum(1)    # (batch, 768)
    count         = mask_expanded.sum(1).clamp(min=1e-9)          # (batch, 1)
    return sum_hidden / count


def last_four_cat(hidden_states: tuple) -> torch.Tensor:
    """
    Concatenate last 4 hidden layers' [CLS] tokens → (batch, 768*4=3072).
    Used by the original BERT paper for NER tasks; good for ablation.
    """
    layers = [hidden_states[i][:, 0, :] for i in [-1, -2, -3, -4]]
    return torch.cat(layers, dim=-1)   # (batch, 3072)


# ─────────────────────────────────────────────────────────────────────────────
# Offline embedding cache  (speeds up training when BERT is frozen)
# ─────────────────────────────────────────────────────────────────────────────

EMBED_CACHE = {
    "train": os.path.join(MODEL_DIR, "embeddings_train.npy"),
    "val":   os.path.join(MODEL_DIR, "embeddings_val.npy"),
    "test":  os.path.join(MODEL_DIR, "embeddings_test.npy"),
}


@torch.no_grad()
def extract_and_cache(loader, extractor: BertFeatureExtractor, device: torch.device, split: str):
    """
    Run all batches through BERT once, save (N, 768) array to disk.
    Subsequent epochs load from cache — no BERT inference cost.
    """
    cache_path = EMBED_CACHE[split]
    if os.path.exists(cache_path):
        logger.info(f"Loading cached embeddings [{split}] from {cache_path}")
        return np.load(cache_path)

    logger.info(f"Extracting BERT embeddings for [{split}] split …")
    extractor.eval().to(device)
    all_cls = []

    for batch in tqdm(loader, desc=f"BERT [{split}]"):
        input_ids      = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        cls, _         = extractor(input_ids, attention_mask)
        all_cls.append(cls.cpu().numpy())

    embeddings = np.concatenate(all_cls, axis=0)   # (N, 768)
    np.save(cache_path, embeddings)
    logger.info(f"Saved {embeddings.shape} embeddings → {cache_path}")
    return embeddings


def load_cached_embeddings(split: str) -> np.ndarray:
    path = EMBED_CACHE[split]
    if not os.path.exists(path):
        raise FileNotFoundError(f"No cached embeddings for '{split}'. Run extract_and_cache first.")
    return np.load(path)
