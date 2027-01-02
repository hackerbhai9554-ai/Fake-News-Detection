"""
TruthLens AI — Phase 3: Multilingual Transformer Trainer (XLM-RoBERTa / DistilBERT)
===================================================================================

Complete, ready-to-run PyTorch + Hugging Face Transformers fine-tuning script
supporting:
  - `xlm-roberta-base`                  (recommended for Hindi + English + Hinglish)
  - `distilbert-base-multilingual-cased` (lighter & ~2x faster multilingual baseline)
  - `bert-base-multilingual-cased`      (mBERT comparison)

Why provide a standalone GPU/MPS script instead of running full XLM-RoBERTa
on an 8 GB M1 CPU during initial Phase 3 setup?
  - `xlm-roberta-base` weights alone are ~1.1 GB, plus PyTorch (~400 MB).
  - Fine-tuning 278M parameters on ~20k examples takes ~40–90 minutes on CPU,
    vs **~6–10 minutes on a free Google Colab T4 GPU** (or Apple MPS with 16+ GB RAM).
  - Meanwhile, TruthLens AI ships a REAL, calibrated, fast Hindi + Multilingual
    TF-IDF (word + char n-gram) model trained locally on the exact same splits!

To run when ready (with GPU / Colab T4 or local PyTorch):
  pip install torch transformers datasets accelerate
  python backend/ml/multilingual_transformer.py \
      --model xlm-roberta-base \
      --dataset hindi \
      --epochs 3 \
      --batch-size 16 \
      --output-dir backend/models/saved_model/xlmr_hindi
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.config import EN_PROCESSED_DIR, HI_PROCESSED_DIR


def load_splits(dataset: str):
    if dataset == "hindi":
        ds_dir = HI_PROCESSED_DIR / "llamalens_hindi"
    elif dataset == "liar2":
        ds_dir = EN_PROCESSED_DIR / "liar2"
    elif dataset == "fakenewsnet":
        ds_dir = EN_PROCESSED_DIR / "fakenewsnet"
    else:
        raise ValueError(f"Unsupported dataset: {dataset}")

    train_df = pd.read_csv(ds_dir / "train.csv")
    valid_df = pd.read_csv(ds_dir / "valid.csv")
    test_df = pd.read_csv(ds_dir / "test.csv")
    return train_df, valid_df, test_df


def train_transformer(
    model_name: str,
    dataset: str,
    output_dir: str,
    epochs: int = 3,
    batch_size: int = 16,
    max_length: int = 256,
    lr: float = 2e-5,
    max_train_samples: int | None = None,
) -> Dict:
    try:
        import torch
        from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
        from transformers import (
            AutoModelForSequenceClassification,
            AutoTokenizer,
            DataCollatorWithPadding,
            Trainer,
            TrainingArguments,
        )
    except ImportError as exc:
        raise ImportError(
            "PyTorch / Transformers not installed in this environment. "
            "Install them with: pip install torch transformers accelerate"
        ) from exc

    device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"[transformer] Device={device} | model={model_name} | dataset={dataset}")

    train_df, valid_df, test_df = load_splits(dataset)
    if max_train_samples and len(train_df) > max_train_samples:
        train_df = train_df.sample(n=max_train_samples, random_state=42).reset_index(drop=True)

    tokenizer = AutoTokenizer.from_pretrained(model_name)

    class TextDataset(torch.utils.data.Dataset):
        def __init__(self, texts, labels):
            self.enc = tokenizer(texts, truncation=True, max_length=max_length, padding=False)
            self.labels = [int(y) for y in labels]

        def __len__(self):
            return len(self.labels)

        def __getitem__(self, idx):
            item = {k: v[idx] for k, v in self.enc.items()}
            item["labels"] = self.labels[idx]
            return item

    # Use raw text (NOT stopword-stripped!) — Transformers rely on full context & grammar!
    tr_ds = TextDataset(train_df["text"].fillna("").astype(str).tolist(), train_df["binary_label"])
    va_ds = TextDataset(valid_df["text"].fillna("").astype(str).tolist(), valid_df["binary_label"])
    te_ds = TextDataset(test_df["text"].fillna("").astype(str).tolist(), test_df["binary_label"])

    model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=2)

    def compute_metrics(eval_pred):
        logits, labels = eval_pred
        probs = torch.softmax(torch.tensor(logits), dim=-1)[:, 1].numpy()
        preds = np.argmax(logits, axis=-1)
        return {
            "accuracy": round(float(accuracy_score(labels, preds)), 4),
            "precision_fake": round(float(precision_score(labels, preds, pos_label=1, zero_division=0)), 4),
            "recall_fake": round(float(recall_score(labels, preds, pos_label=1, zero_division=0)), 4),
            "f1_macro": round(float(f1_score(labels, preds, average="macro", zero_division=0)), 4),
            "roc_auc": round(float(roc_auc_score(labels, probs)), 4),
        }

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    args = TrainingArguments(
        output_dir=str(out_path),
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size * 2,
        learning_rate=lr,
        weight_decay=0.01,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="f1_macro",
        greater_is_better=True,
        fp16=(device == "cuda"),
        report_to="none",
        logging_steps=50,
    )

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=tr_ds,
        eval_dataset=va_ds,
        processing_class=tokenizer,
        data_collator=DataCollatorWithPadding(tokenizer),
        compute_metrics=compute_metrics,
    )

    trainer.train()
    test_metrics = trainer.evaluate(te_ds)
    trainer.save_model(str(out_path))
    tokenizer.save_pretrained(str(out_path))

    summary = {
        "model_name": model_name,
        "dataset": dataset,
        "device": device,
        "epochs": epochs,
        "max_length": max_length,
        "test_metrics": test_metrics,
    }
    (out_path / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("[transformer] Test metrics:", json.dumps(test_metrics, indent=2))
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fine-tune XLM-RoBERTa / mBERT / DistilBERT")
    parser.add_argument("--model", default="xlm-roberta-base")
    parser.add_argument("--dataset", choices=["hindi", "liar2", "fakenewsnet"], default="hindi")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--max-train-samples", type=int, default=None)
    parser.add_argument("--output-dir", default="backend/models/saved_model/xlmr_hindi")
    args = parser.parse_args()
    train_transformer(
        model_name=args.model,
        dataset=args.dataset,
        output_dir=args.output_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        max_length=args.max_length,
        lr=args.lr,
        max_train_samples=args.max_train_samples,
    )
