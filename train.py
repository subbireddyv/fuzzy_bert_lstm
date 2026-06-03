# =============================================================================
# train.py — Full training pipeline with early stopping & checkpointing
# =============================================================================

import os
import logging
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import ReduceLROnPlateau
from sklearn.utils.class_weight import compute_class_weight
from tqdm import tqdm

from config import *
from lstm_model import build_model

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def get_device():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Using device: {device}")
    return device


def compute_class_weights(train_df) -> torch.Tensor:
    """Compute inverse-frequency class weights to handle class imbalance."""
    labels  = train_df["label"].values
    classes = np.array([0, 1, 2])
    weights = compute_class_weight("balanced", classes=classes, y=labels)
    logger.info(f"Class weights: {dict(zip(['Neg','Neu','Pos'], weights.round(3)))}")
    return torch.tensor(weights, dtype=torch.float)


# ─────────────────────────────────────────────────────────────────────────────
# Training step
# ─────────────────────────────────────────────────────────────────────────────

def train_epoch(model, loader, optimizer, criterion, device, scaler=None):
    model.train()
    total_loss, correct, total = 0.0, 0, 0

    for batch in tqdm(loader, desc="  Train", leave=False):
        input_ids      = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels         = batch["label"].to(device)

        optimizer.zero_grad()

        if scaler:  # mixed-precision
            with torch.cuda.amp.autocast():
                logits, _ = model(input_ids, attention_mask)
                loss      = criterion(logits, labels)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
        else:
            logits, _ = model(input_ids, attention_mask)
            loss      = criterion(logits, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

        total_loss += loss.item() * labels.size(0)
        preds       = logits.argmax(dim=-1)
        correct    += (preds == labels).sum().item()
        total      += labels.size(0)

    return total_loss / total, correct / total


# ─────────────────────────────────────────────────────────────────────────────
# Validation step
# ─────────────────────────────────────────────────────────────────────────────

@torch.no_grad()
def evaluate_epoch(model, loader, criterion, device):
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    all_probs, all_labels = [], []

    for batch in tqdm(loader, desc="  Val  ", leave=False):
        input_ids      = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels         = batch["label"].to(device)

        logits, probs = model(input_ids, attention_mask)
        loss = criterion(logits, labels)

        total_loss += loss.item() * labels.size(0)
        preds       = logits.argmax(dim=-1)
        correct    += (preds == labels).sum().item()
        total      += labels.size(0)

        all_probs.append(probs.cpu().numpy())
        all_labels.append(labels.cpu().numpy())

    all_probs  = np.concatenate(all_probs,  axis=0)   # (N, 3)
    all_labels = np.concatenate(all_labels, axis=0)   # (N,)

    return total_loss / total, correct / total, all_probs, all_labels


# ─────────────────────────────────────────────────────────────────────────────
# Main training loop
# ─────────────────────────────────────────────────────────────────────────────

def train(train_loader, val_loader, train_df, variant: str = "cls"):
    device = get_device()
    model  = build_model(variant).to(device)

    # Count trainable parameters
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_p   = sum(p.numel() for p in model.parameters())
    logger.info(f"Model parameters — trainable: {trainable:,}  total: {total_p:,}")

    # Loss with class weighting
    class_weights = compute_class_weights(train_df).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=0.1)

    # Optimizer — only update non-frozen params
    optimizer = optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY,
    )
    scheduler = ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=2)

    # Mixed precision (if CUDA available)
    scaler = torch.cuda.amp.GradScaler() if torch.cuda.is_available() else None

    # Checkpointing
    best_val_loss  = float("inf")
    patience_count = 0
    checkpoint_path = os.path.join(MODEL_DIR, f"best_model_{variant}.pt")

    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}

    logger.info(f"\n{'─'*55}")
    logger.info(f"  Starting training  |  variant={variant}  |  epochs={EPOCHS}")
    logger.info(f"{'─'*55}")

    for epoch in range(1, EPOCHS + 1):
        logger.info(f"\nEpoch {epoch}/{EPOCHS}")

        train_loss, train_acc = train_epoch(model, train_loader, optimizer, criterion, device, scaler)
        val_loss, val_acc, val_probs, val_labels = evaluate_epoch(model, val_loader, criterion, device)

        scheduler.step(val_loss)
        current_lr = optimizer.param_groups[0]["lr"]

        logger.info(
            f"  train_loss={train_loss:.4f}  train_acc={train_acc:.4f} | "
            f"val_loss={val_loss:.4f}  val_acc={val_acc:.4f}  lr={current_lr:.2e}"
        )

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        # Checkpointing
        if val_loss < best_val_loss:
            best_val_loss  = val_loss
            patience_count = 0
            torch.save({
                "epoch":        epoch,
                "model_state":  model.state_dict(),
                "optimizer":    optimizer.state_dict(),
                "val_loss":     val_loss,
                "val_acc":      val_acc,
                "variant":      variant,
            }, checkpoint_path)
            logger.info(f"  ✓ Checkpoint saved (val_loss={val_loss:.4f})")
        else:
            patience_count += 1
            logger.info(f"  No improvement ({patience_count}/{PATIENCE})")
            if patience_count >= PATIENCE:
                logger.info("  Early stopping triggered.")
                break

    logger.info(f"\nBest val_loss: {best_val_loss:.4f} | Checkpoint: {checkpoint_path}")
    return model, history, checkpoint_path


# ─────────────────────────────────────────────────────────────────────────────
# Load checkpoint
# ─────────────────────────────────────────────────────────────────────────────

def load_best_model(variant: str = "cls"):
    device          = get_device()
    model           = build_model(variant).to(device)
    checkpoint_path = os.path.join(MODEL_DIR, f"best_model_{variant}.pt")

    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"No checkpoint found at {checkpoint_path}")

    ckpt = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(ckpt["model_state"])
    logger.info(f"Loaded model from epoch {ckpt['epoch']} — val_loss={ckpt['val_loss']:.4f}")
    return model, device
