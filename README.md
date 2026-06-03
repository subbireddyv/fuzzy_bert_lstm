# Fuzzy Recommendation Generation through Sentiment Analysis using BERT and LSTM

A hybrid deep learning + fuzzy inference system for product recommendation,
using contextual sentiment analysis on Amazon Reviews.

---

## Architecture

```
Amazon Reviews (Electronics, 5-core)
          │
          ▼
  Data Preprocessing
  ├─ Text cleaning
  ├─ Rating → Sentiment label (1-2★ Neg | 3★ Neu | 4-5★ Pos)
  └─ Stratified train/val/test split (70/15/15)
          │
          ▼
  BERT (bert-base-uncased)
  └─ [CLS] token embedding  →  (batch, 768)
          │
          ▼
  Bidirectional LSTM
  ├─ hidden=256, layers=2, dropout=0.3
  └─ FC head  →  softmax(3 classes)
          │
          ▼
  Fuzzy Inference System (Mamdani)
  ├─ Input 1: P(Positive) from softmax
  ├─ Input 2: helpful_votes ratio
  ├─ 9 fuzzy rules
  └─ Centroid defuzzification  →  score ∈ [0, 10]
          │
          ▼
  Recommendation Engine
  └─ Aggregate per-product scores → Top-K ranked list
```

---

## Project Structure

```
fuzzy_bert_lstm/
├── config.py           # All hyperparameters and paths
├── data_loader.py      # Download, parse, preprocess, PyTorch Dataset
├── bert_embeddings.py  # BERT feature extractor + caching utilities
├── lstm_model.py       # BertLSTMClassifier + token-level ablation variant
├── fuzzy_system.py     # Mamdani FIS with skfuzzy
├── recommender.py      # Scoring, aggregation, Top-K generation
├── train.py            # Training loop, early stopping, checkpointing
├── evaluate.py         # Metrics, plots, results export
├── main.py             # Entry point
└── requirements.txt
```

---

## Setup

```bash
# 1. Create virtual environment
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run full pipeline
python main.py --mode full --variant cls --top_k 10
```

### CLI Arguments

| Argument   | Options             | Default | Description                          |
|------------|---------------------|---------|--------------------------------------|
| `--mode`   | train / eval / full | full    | Pipeline stage to run                |
| `--variant`| cls / token         | cls     | Model variant (cls = CLS-level LSTM) |
| `--top_k`  | int                 | 10      | K for recommendation report          |

---

## Outputs

| File                              | Description                          |
|-----------------------------------|--------------------------------------|
| `results/confusion_matrix.png`    | Count + normalised confusion matrices|
| `results/training_history.png`    | Loss & accuracy curves               |
| `results/fuzzy_distribution.png`  | Fuzzy score histogram + tier pie     |
| `results/recommendation_metrics.png` | P@K, R@K, NDCG@K, MAP bar chart |
| `results/results_summary.json`    | All metrics in JSON                  |
| `models/best_model_cls.pt`        | Best checkpoint                      |
| `data/processed.csv`              | Cleaned, labelled dataset            |

---

## Key Design Decisions

### Why BERT + LSTM?
BERT produces a rich [CLS] representation capturing bidirectional
context. The LSTM then models temporal/sequential patterns across
the BERT representation, while also enabling easy extension to
multi-sentence or multi-turn review sequences. The two architectures
are complementary, not redundant.

### Why Fuzzy Logic?
Pure argmax (positive/negative) is a hard boundary. Real user
sentiment is graduated — "mostly positive with minor caveats." The
Mamdani FIS maps P(Positive) and review helpfulness to a continuous
[0,10] score, enabling richer ranking than binary classification.

### Class Imbalance
Amazon reviews are heavily skewed toward 4-5 stars. We address this
with: (1) stratified splits, (2) inverse-frequency class weighting in
CrossEntropyLoss, and (3) label smoothing (ε=0.1).

---

## Citation (for paper)

```bibtex
@misc{fuzzy_bert_lstm_2024,
  title  = {Fuzzy Recommendation Generation through Sentiment Analysis using BERT and LSTM},
  year   = {2024},
  note   = {Amazon Electronics Reviews (5-core), SNAP Dataset}
}
```
