from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer


LABEL_MAP = {
    0: "Non-Propaganda",
    1: "Propaganda",
}


def _resolve_checkpoint_dir(model_root: str | Path) -> Path:
    model_root = Path(model_root)

    if (model_root / "config.json").exists():
        return model_root

    trainer_state_candidates = sorted(model_root.rglob("trainer_state.json"))
    for trainer_state_path in trainer_state_candidates:
        with trainer_state_path.open("r", encoding="utf-8") as f:
            trainer_state = json.load(f)
        best_checkpoint = trainer_state.get("best_model_checkpoint")
        if best_checkpoint:
            best_path = Path(best_checkpoint)
            if not best_path.is_absolute():
                best_path = Path.cwd() / best_path
            if best_path.exists():
                return best_path

    checkpoint_dirs = sorted(
        model_root.rglob("checkpoint-*"),
        key=lambda p: int(p.name.split("-")[-1]) if "-" in p.name else -1,
        reverse=True,
    )
    for checkpoint_dir in checkpoint_dirs:
        if (checkpoint_dir / "config.json").exists():
            return checkpoint_dir

    raise FileNotFoundError(f"No checkpoint found under {model_root}")


def _select_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


class PropagandaPredictor:
    def __init__(self, model_root: str | Path):
        self.checkpoint_dir = _resolve_checkpoint_dir(model_root)
        self.device = _select_device()
        self.tokenizer = AutoTokenizer.from_pretrained(self.checkpoint_dir)
        self.model = AutoModelForSequenceClassification.from_pretrained(self.checkpoint_dir)
        self.model.to(self.device)
        self.model.eval()

    def predict(self, text: str) -> dict[str, Any]:
        cleaned_text = text.strip()
        if not cleaned_text:
            raise ValueError("Please enter some text.")

        encoded = self.tokenizer(
            cleaned_text,
            return_tensors="pt",
            truncation=True,
            padding=True,
            max_length=256,
        )
        encoded = {key: value.to(self.device) for key, value in encoded.items()}

        with torch.no_grad():
            outputs = self.model(**encoded)
            probabilities = torch.softmax(outputs.logits, dim=-1)[0].detach().cpu().tolist()

        predicted_idx = int(torch.argmax(outputs.logits, dim=-1).item())
        confidence = float(probabilities[predicted_idx])

        return {
            "label": LABEL_MAP[predicted_idx],
            "confidence": confidence,
            "probabilities": {
                LABEL_MAP[0]: float(probabilities[0]),
                LABEL_MAP[1]: float(probabilities[1]),
            },
            "checkpoint_dir": str(self.checkpoint_dir),
            "device": str(self.device),
        }
