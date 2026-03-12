# distilbert-sst

Fine-tunes `distilbert-base-uncased` on the Stanford Sentiment Treebank (SST) and characterises how accuracy scales with training epochs and dataset size.

## Overview

Transfer learning dramatically reduces the labelled data needed for sentiment classification, but the relationship between fine-tuning budget and performance is non-linear. This project wraps the Hugging Face `Trainer` API to sweep over epoch counts (1–10) and training-set sizes (50, 100, 400, 800 samples), saves a checkpoint per configuration, evaluates every checkpoint on the SST validation and test sets, and plots two learning curves: accuracy vs. epochs and accuracy vs. training size.

## Tech Stack

- **Python 3** — core language
- `transformers` — `DistilBertForSequenceClassification`, `AutoTokenizer`, `Trainer`, `TrainingArguments`
- `datasets` (Hugging Face) — dataset loading and tokenisation
- `polars` — fast JSON dataset I/O
- `torch` — model inference and GPU support
- `matplotlib` — learning curve plots (`per_epoch.png`, `per_size.png`)
- `scikit-learn` — `StratifiedShuffleSplit` for balanced subsampling
- Dataset: Stanford Sentiment Treebank (`sst_train.json`, `sst_valid.json`, `sst_test.json`)

## Project Structure

```
distilbert-sst/
├── main.py          # Full training, evaluation, experiment, and test driver
├── sst_train.json   # SST training split
├── sst_valid.json   # SST validation split
├── sst_test.json    # SST test split
└── requirements.txt # transformers, datasets, torch, polars, scikit-learn, matplotlib, etc.
```

## Usage

```bash
pip install -r requirements.txt

# Train with 800 samples for 2 epochs
python main.py --train \
  --file_folder ./ \
  --epoch 2 \
  --train_size 800 \
  --model_dir ./models \
  --best_model_name mybestmodel

# Evaluate saved checkpoints and plot learning curves
python main.py --test \
  --file_folder ./ \
  --model_dir ./models
```

## Results / Output

Each checkpoint is evaluated on the SST validation and test sets. The script prints final accuracy for each configuration and saves:
- `per_epoch.png` — validation and test accuracy across training epochs (fixed 800 training samples)
- `per_size.png` — validation and test accuracy across training sizes (fixed 3 epochs)

Sample inference at the end of training:
```
Sentence: 'This movie was fantastic...' -> Sentiment: 1
Sentence: 'It was a complete waste...'  -> Sentiment: 0
```
