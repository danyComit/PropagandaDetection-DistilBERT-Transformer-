# 10-Minute Live Demo + Oral Discussion

## Slide 1: Problem (1 minute)
- Propaganda detection as a business risk monitoring problem.
- Why it matters for trust, reputation, and decisions.

## Slide 2: Data + Method (2 minutes)
- SemEval dataset converted to binary classification.
- Transformer fine-tuning pipeline.
- Mention selected model(s): DistilBERT and optionally RoBERTa.

## Slide 3: Results (2 minutes)
- Show `metrics_table.csv`.
- Explain precision, recall, F1 briefly.
- Identify best model and why.

## Slide 4: Business Interpretation (2 minutes)
- How predictions feed monitoring dashboards.
- How team can prioritize human review.
- Expected operational impact.

## Slide 5: Reflection (2 minutes)
- What ML improved vs manual process.
- Main limitations and ethical concerns.
- What you would improve next (more data, explainability, multilingual support).

## Live Demo Steps (1 minute)
```bash
python src/main.py --data_path data/propaganda_data.csv --model_names distilbert-base-uncased
```
- Open `outputs/metrics_table.csv` and explain key numbers.
