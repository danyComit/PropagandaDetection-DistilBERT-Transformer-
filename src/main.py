from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from data_utils import load_dataset, split_dataset
from transformer_model import train_and_evaluate_transformer, TransformerConfig


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Transformer-based Propaganda Detection")
    parser.add_argument("--data_path", type=str, default="data/propaganda_data.csv")
    parser.add_argument("--output_dir", type=str, default="outputs")

    parser.add_argument(
        "--model_names",
        type=str,
        default="distilbert-base-uncased",
        help="Comma-separated model list, e.g., distilbert-base-uncased,roberta-base",
    )
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--max_length", type=int, default=256)

    return parser.parse_args()


def save_metrics(metrics: dict, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    with open(output_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    rows = []
    for model_name, result in metrics.items():
        row = {"model": model_name}
        row.update(result["metrics"])
        rows.append(row)

    pd.DataFrame(rows).to_csv(output_dir / "metrics_table.csv", index=False)


def main() -> None:
    args = parse_args()
    df = load_dataset(args.data_path)
    splits = split_dataset(df)

    output_dir = Path(args.output_dir)
    all_results: dict = {}

    model_list = [m.strip() for m in args.model_names.split(",") if m.strip()]
    if not model_list:
        raise ValueError("No models provided. Use --model_names")

    for model_name in model_list:
        cfg = TransformerConfig(
            model_name=model_name,
            epochs=args.epochs,
            learning_rate=args.lr,
            max_length=args.max_length,
        )
        run_output_dir = output_dir / model_name.replace("/", "_")

        result = train_and_evaluate_transformer(
            splits.x_train,
            splits.y_train,
            splits.x_val,
            splits.y_val,
            splits.x_test,
            splits.y_test,
            run_output_dir,
            cfg,
        )

        all_results[model_name] = {"metrics": result["metrics"]}

    save_metrics(all_results, output_dir)

    print("\n=== Final Metrics ===")
    for model_name, result in all_results.items():
        m = result["metrics"]
        print(
            f"{model_name:30s} | "
            f"Acc: {m['accuracy']:.4f} | "
            f"Prec: {m['precision']:.4f} | "
            f"Rec: {m['recall']:.4f} | "
            f"F1: {m['f1']:.4f}"
        )


if __name__ == "__main__":
    main()
