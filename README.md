# Final Project: Transformer-Based Propaganda Detection

This project is designed for a business-focused ML final project using a SemEval-style propaganda dataset.

## Project Goal
Detect propaganda in text and translate model results into business value (e.g., media monitoring, misinformation risk tracking, and content moderation support).

## Folder Structure

- `src/`: training and evaluation code
- `data/`: dataset CSV (`text`, `label`)
- `outputs/`: metrics and saved model artifacts
- `scripts/`: helper scripts

## 1) Environment Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## 2) Prepare Data

### Option A: Convert official SemEval raw files

If raw files are under `data/raw/datasets/`:

```bash
python scripts/convert_semeval_to_binary_csv.py
```

This creates `data/propaganda_data.csv`.

### Option B: Quick local smoke test

```bash
python scripts/prepare_sample_data.py
```

## 3) Train and Evaluate Transformer Model(s)

Single model:

```bash
python src/main.py --data_path data/propaganda_data.csv --model_names distilbert-base-uncased --epochs 3
```

Compare two transformer models for model selection justification:

```bash
python src/main.py --data_path data/propaganda_data.csv --model_names distilbert-base-uncased,roberta-base --epochs 3
```

## 4) Outputs

Generated files:

- `outputs/metrics.json`
- `outputs/metrics_table.csv`
- per-model training artifacts under `outputs/<model_name>/`

## Model Weights

Trained checkpoints, optimizer states, and large generated artifacts are intentionally not stored in Git. Keep model weights outside the repository, for example on the Hugging Face Hub, Google Drive, or another artifact store, and load them locally when needed.

## 5) Launch the Demo Interface

After training finishes, start the local prediction interface:

```bash
python app.py
```

The app auto-loads the best saved checkpoint and lets you paste text to get:

- predicted class
- confidence score
- class probabilities

## 6) Suggested Report Narrative (Business + ML)

- Business problem: organizations need early detection of manipulative messaging.
- Why important: supports reputation, trust, and decision quality.
- Method: transformer fine-tuning for contextual language understanding.
- Model comparison: justify best model by F1 (and precision/recall trade-off).
- Business interpretation: how to use predictions in monitoring workflows.
- Reflection: limits (bias, domain drift, explainability) and future improvements.
