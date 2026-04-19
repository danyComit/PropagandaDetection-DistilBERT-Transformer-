# Data Instructions

This project trains from:

- `data/propaganda_data.csv`

Required columns:

- `text`
- `label` (`0` = non-propaganda, `1` = propaganda)

## Using SemEval Raw Files

If you downloaded SemEval files to `data/raw/datasets`, run:

```bash
python scripts/convert_semeval_to_binary_csv.py
```

This creates:

- `data/propaganda_data.csv`

Optional debug format with metadata:

```bash
python scripts/convert_semeval_to_binary_csv.py --include_meta
```
