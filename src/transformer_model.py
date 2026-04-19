from __future__ import annotations

from dataclasses import dataclass
import inspect
from pathlib import Path
from typing import Dict, Any

import numpy as np
from datasets import Dataset
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    Trainer,
    TrainingArguments,
)


@dataclass
class TransformerConfig:
    model_name: str = "distilbert-base-uncased"
    max_length: int = 256
    learning_rate: float = 2e-5
    train_batch_size: int = 16
    eval_batch_size: int = 32
    epochs: int = 3
    weight_decay: float = 0.01


def _compute_metrics(eval_pred) -> Dict[str, float]:
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=1)
    return {
        "accuracy": accuracy_score(labels, preds),
        "precision": precision_score(labels, preds, zero_division=0),
        "recall": recall_score(labels, preds, zero_division=0),
        "f1": f1_score(labels, preds, zero_division=0),
    }


def _to_hf_dataset(texts, labels) -> Dataset:
    return Dataset.from_dict({"text": list(texts), "label": list(labels)})


def train_and_evaluate_transformer(
    x_train,
    y_train,
    x_val,
    y_val,
    x_test,
    y_test,
    output_dir: str | Path,
    cfg: TransformerConfig | None = None,
) -> Dict[str, Any]:
    cfg = cfg or TransformerConfig()
    output_dir = Path(output_dir)
    model_dir = output_dir / "models" / "transformer"
    log_dir = output_dir / "logs" / "transformer"
    model_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(cfg.model_name)
    model = AutoModelForSequenceClassification.from_pretrained(cfg.model_name, num_labels=2)

    train_ds = _to_hf_dataset(x_train, y_train)
    val_ds = _to_hf_dataset(x_val, y_val)
    test_ds = _to_hf_dataset(x_test, y_test)

    def tokenize(batch):
        return tokenizer(batch["text"], truncation=True, padding="max_length", max_length=cfg.max_length)

    train_ds = train_ds.map(tokenize, batched=True)
    val_ds = val_ds.map(tokenize, batched=True)
    test_ds = test_ds.map(tokenize, batched=True)

    train_ds = train_ds.remove_columns(["text"])
    val_ds = val_ds.remove_columns(["text"])
    test_ds = test_ds.remove_columns(["text"])

    train_ds.set_format("torch")
    val_ds.set_format("torch")
    test_ds.set_format("torch")

    training_args_kwargs = {
        "output_dir": str(model_dir),
        "save_strategy": "epoch",
        "learning_rate": cfg.learning_rate,
        "per_device_train_batch_size": cfg.train_batch_size,
        "per_device_eval_batch_size": cfg.eval_batch_size,
        "num_train_epochs": cfg.epochs,
        "weight_decay": cfg.weight_decay,
        "logging_dir": str(log_dir),
        "load_best_model_at_end": True,
        "metric_for_best_model": "f1",
        "greater_is_better": True,
        "report_to": "none",
    }

    training_args_signature = inspect.signature(TrainingArguments.__init__)
    if "evaluation_strategy" in training_args_signature.parameters:
        training_args_kwargs["evaluation_strategy"] = "epoch"
    else:
        training_args_kwargs["eval_strategy"] = "epoch"

    args = TrainingArguments(**training_args_kwargs)

    trainer_kwargs = {
        "model": model,
        "args": args,
        "train_dataset": train_ds,
        "eval_dataset": val_ds,
        "compute_metrics": _compute_metrics,
    }

    trainer_signature = inspect.signature(Trainer.__init__)
    if "tokenizer" in trainer_signature.parameters:
        trainer_kwargs["tokenizer"] = tokenizer
    else:
        trainer_kwargs["processing_class"] = tokenizer

    trainer = Trainer(**trainer_kwargs)

    trainer.train()
    test_metrics = trainer.evaluate(test_ds)

    return {
        "metrics": {
            "accuracy": float(test_metrics["eval_accuracy"]),
            "precision": float(test_metrics["eval_precision"]),
            "recall": float(test_metrics["eval_recall"]),
            "f1": float(test_metrics["eval_f1"]),
        },
        "trainer": trainer,
    }
