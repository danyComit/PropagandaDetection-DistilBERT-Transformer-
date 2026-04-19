from __future__ import annotations

import argparse
import csv
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple


@dataclass
class Span:
    start: int
    end: int


SENTENCE_SPLIT_RE = re.compile(r"[^.!?\n]+[.!?]?", re.MULTILINE)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert SemEval propaganda spans into sentence-level binary CSV"
    )
    parser.add_argument(
        "--raw_dir",
        type=Path,
        default=Path("data/raw/datasets"),
        help="Directory that contains train-task1-SI.labels and train-articles/",
    )
    parser.add_argument(
        "--output_csv",
        type=Path,
        default=Path("data/propaganda_data.csv"),
        help="Output CSV path with columns: text,label",
    )
    parser.add_argument(
        "--include_meta",
        action="store_true",
        help="Include article_id and offsets in output for debugging",
    )
    return parser.parse_args()


def load_spans(labels_file: Path) -> Dict[str, List[Span]]:
    spans_by_article: Dict[str, List[Span]] = {}
    with labels_file.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            article_id, start, end = line.split("\t")
            spans_by_article.setdefault(article_id, []).append(Span(int(start), int(end)))

    for article_id in spans_by_article:
        spans_by_article[article_id].sort(key=lambda s: s.start)
    return spans_by_article


def split_sentences(text: str) -> List[Tuple[str, int, int]]:
    sentences: List[Tuple[str, int, int]] = []
    for m in SENTENCE_SPLIT_RE.finditer(text):
        raw = m.group(0)
        start = m.start()
        end = m.end()
        cleaned = raw.strip()
        if not cleaned:
            continue

        left_trim = len(raw) - len(raw.lstrip())
        right_trim = len(raw) - len(raw.rstrip())
        adj_start = start + left_trim
        adj_end = end - right_trim

        if adj_end > adj_start and re.search(r"\w", cleaned):
            sentences.append((cleaned, adj_start, adj_end))

    return sentences


def overlaps(a_start: int, a_end: int, b_start: int, b_end: int) -> bool:
    return max(a_start, b_start) < min(a_end, b_end)


def sentence_has_propaganda(sent_start: int, sent_end: int, spans: List[Span]) -> bool:
    for span in spans:
        if span.start >= sent_end:
            break
        if overlaps(sent_start, sent_end, span.start, span.end):
            return True
    return False


def convert(raw_dir: Path, output_csv: Path, include_meta: bool) -> None:
    labels_file = raw_dir / "train-task1-SI.labels"
    articles_dir = raw_dir / "train-articles"

    if not labels_file.exists():
        raise FileNotFoundError(f"Missing labels file: {labels_file}")
    if not articles_dir.exists():
        raise FileNotFoundError(f"Missing articles directory: {articles_dir}")

    spans_by_article = load_spans(labels_file)

    rows: List[List[str | int]] = []
    article_files = sorted(articles_dir.glob("article*.txt"))

    for article_path in article_files:
        article_id = article_path.stem.replace("article", "")
        text = article_path.read_text(encoding="utf-8", errors="ignore")
        spans = spans_by_article.get(article_id, [])

        for sent_text, sent_start, sent_end in split_sentences(text):
            label = 1 if sentence_has_propaganda(sent_start, sent_end, spans) else 0
            if include_meta:
                rows.append([sent_text, label, article_id, sent_start, sent_end])
            else:
                rows.append([sent_text, label])

    output_csv.parent.mkdir(parents=True, exist_ok=True)

    if include_meta:
        headers = ["text", "label", "article_id", "start", "end"]
    else:
        headers = ["text", "label"]

    with output_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(headers)
        writer.writerows(rows)

    positive = sum(int(r[1]) for r in rows)
    total = len(rows)
    print(f"Saved: {output_csv}")
    print(f"Rows: {total}")
    print(f"Positive: {positive}")
    print(f"Negative: {total - positive}")


def main() -> None:
    args = parse_args()
    convert(args.raw_dir, args.output_csv, args.include_meta)


if __name__ == "__main__":
    main()
