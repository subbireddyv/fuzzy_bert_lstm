# =============================================================================
# lstm_model.py — BERT + Bidirectional LSTM sentiment classifier
# =============================================================================
"""
Architecture (paper methodology):

    Input text
        ↓  BertTokenizer (WordPiece, max_len=128)
        ↓  BERT encoder  → [CLS] embedding  (dim=768)
        ↓  BiLSTM        (hidden=256, layers=2, dropout=0.3)
           → concatenate forward + backward final hidden states (dim=512)
        ↓  LayerNorm + Dropout
        ↓  FC  512 → 128 + ReLU
        ↓  FC  128 → 3   (Negative / Neutral / Positive)
        ↓  Softmax

Rationale for BERT + LSTM (vs. BERT alone):
    BERT produces a *single* CLS vector — a static snapshot.
    Wrapping it in an LSTM lets the network model sequential dependencies
    across a *sequence* of BERT embeddings (we also support token-level
    LSTM over the full sequence; see BertLSTMTokenLevel below).
    The BiLSTM additionally captures left-to-right AND right-to-left context
    which is complementary to BERT's bidirectional attention.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import BertModel

from config import *


# ─────────────────────────────────────────────────────────────────────────────
# Primary Model: BERT [CLS] → BiLSTM
# ─────────────────────────────────────────────────────────────────────────────

class BertLSTMClassifier(nn.Module):
    """
    Sentence-level model.

    In training loop:
        1. BERT extracts [CLS] embedding: (batch, 768)
        2. We unsqueeze to (batch, 1, 768) — treating each review as a
           single time-step in the LSTM (suitable when BERT is frozen).
        3. BiLSTM processes the sequence.
        4. Final FC layers predict sentiment class.
    """

    def __init__(
        self,
        bert_model_name : str  = BERT_MODEL_NAME,
        hidden_size     : int  = LSTM_HIDDEN_SIZE,
        num_layers      : int  = LSTM_NUM_LAYERS,
        dropout         : float= LSTM_DROPOUT,
        bidirectional   : bool = LSTM_BIDIRECTIONAL,
        num_classes     : int  = NUM_CLASSES,
        freeze_bert     : bool = FREEZE_BERT,
    ):
        super().__init__()
        self.bidirectional = bidirectional
        self.hidden_size   = hidden_size

        # ── BERT backbone ──────────────────────────────────────────────────
        self.bert = BertModel.from_pretrained(bert_model_name)
        if freeze_bert:
            for p in self.bert.parameters():
                p.requires_grad = False

        bert_dim = self.bert.config.hidden_size  # 768

        # ── BiLSTM ────────────────────────────────────────────────────────
        self.lstm = nn.LSTM(
            input_size    = bert_dim,
            hidden_size   = hidden_size,
            num_layers    = num_layers,
            batch_first   = True,
            bidirectional = bidirectional,
            dropout       = dropout if num_layers > 1 else 0.0,
        )

        lstm_out_dim = hidden_size * (2 if bidirectional else 1)

        # ── Classification head ────────────────────────────────────────────
        self.norm    = nn.LayerNorm(lstm_out_dim)
        self.dropout = nn.Dropout(dropout)
        self.fc1     = nn.Linear(lstm_out_dim, 128)
        self.fc2     = nn.Linear(128, num_classes)

        self._init_weights()

    def _init_weights(self):
        nn.init.xavier_uniform_(self.fc1.weight)
        nn.init.xavier_uniform_(self.fc2.weight)
        nn.init.zeros_(self.fc1.bias)
        nn.init.zeros_(self.fc2.bias)

    def forward(self, input_ids, attention_mask):
        """
        Args:
            input_ids      : (batch, seq_len)
            attention_mask : (batch, seq_len)

        Returns:
            logits : (batch, num_classes)
            probs  : (batch, num_classes)  ← softmax probabilities
        """
        # 1. BERT encoding
        bert_out   = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        cls_embed  = bert_out.last_hidden_state[:, 0, :]   # (batch, 768)

        # 2. Unsqueeze → treat as single time-step
        lstm_in    = cls_embed.unsqueeze(1)                 # (batch, 1, 768)

        # 3. BiLSTM
        lstm_out, (hn, _) = self.lstm(lstm_in)             # lstm_out: (batch, 1, lstm_out_dim)

        # Use last time-step output
        feat = lstm_out[:, -1, :]                          # (batch, lstm_out_dim)

        # 4. Classify
        feat   = self.norm(feat)
        feat   = self.dropout(feat)
        feat   = F.relu(self.fc1(feat))
        feat   = self.dropout(feat)
        logits = self.fc2(feat)                            # (batch, num_classes)
        probs  = F.softmax(logits, dim=-1)

        return logits, probs


# ─────────────────────────────────────────────────────────────────────────────
# Variant: Token-level LSTM (for ablation study)
# ─────────────────────────────────────────────────────────────────────────────

class BertLSTMTokenLevel(nn.Module):
    """
    Token-level variant:
        BERT last hidden state (batch, seq_len, 768) → BiLSTM over all tokens.

    Better captures fine-grained syntactic patterns at the cost of higher
    compute. Used for ablation comparison in the paper.
    """

    def __init__(
        self,
        bert_model_name : str  = BERT_MODEL_NAME,
        hidden_size     : int  = LSTM_HIDDEN_SIZE,
        num_layers      : int  = LSTM_NUM_LAYERS,
        dropout         : float= LSTM_DROPOUT,
        bidirectional   : bool = LSTM_BIDIRECTIONAL,
        num_classes     : int  = NUM_CLASSES,
        freeze_bert     : bool = FREEZE_BERT,
    ):
        super().__init__()
        self.bert = BertModel.from_pretrained(bert_model_name)
        if freeze_bert:
            for p in self.bert.parameters():
                p.requires_grad = False

        bert_dim     = self.bert.config.hidden_size
        lstm_out_dim = hidden_size * (2 if bidirectional else 1)

        self.lstm    = nn.LSTM(
            input_size=bert_dim, hidden_size=hidden_size,
            num_layers=num_layers, batch_first=True,
            bidirectional=bidirectional,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.attn_w  = nn.Linear(lstm_out_dim, 1)   # attention over time-steps
        self.norm    = nn.LayerNorm(lstm_out_dim)
        self.dropout = nn.Dropout(dropout)
        self.fc      = nn.Linear(lstm_out_dim, num_classes)

    def forward(self, input_ids, attention_mask):
        bert_out   = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        seq_hidden = bert_out.last_hidden_state             # (batch, seq, 768)

        lstm_out, _ = self.lstm(seq_hidden)                 # (batch, seq, lstm_out_dim)

        # Attention pooling
        scores = self.attn_w(lstm_out).squeeze(-1)          # (batch, seq)
        # Mask padding tokens
        mask   = (attention_mask == 0)
        scores = scores.masked_fill(mask, float("-inf"))
        weights = F.softmax(scores, dim=-1).unsqueeze(-1)   # (batch, seq, 1)
        context = (lstm_out * weights).sum(dim=1)           # (batch, lstm_out_dim)

        context = self.norm(context)
        context = self.dropout(context)
        logits  = self.fc(context)
        probs   = F.softmax(logits, dim=-1)
        return logits, probs


# ─────────────────────────────────────────────────────────────────────────────
# Model factory
# ─────────────────────────────────────────────────────────────────────────────

def build_model(variant: str = "cls") -> nn.Module:
    """
    Args:
        variant : "cls"   → BertLSTMClassifier  (default)
                  "token" → BertLSTMTokenLevel   (ablation)
    """
    if variant == "cls":
        return BertLSTMClassifier()
    elif variant == "token":
        return BertLSTMTokenLevel()
    else:
        raise ValueError(f"Unknown variant '{variant}'. Choose 'cls' or 'token'.")
