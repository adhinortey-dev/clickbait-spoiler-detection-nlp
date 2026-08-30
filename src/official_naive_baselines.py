#!/usr/bin/env python3
"""Run official PAN/Webis naive baseline logic in Kaggle CSV format.

Official baseline behavior:
- Task 1: predict "passage" for every example.
- Task 2: use the target article title as the spoiler.
"""

import csv
import json
import re
from collections import Counter
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
TASK1_DATA = PROJECT_ROOT / "task1" / "data"
TASK2_DATA = PROJECT_ROOT / "task2" / "data"
SUBMISSIONS_DIR = PROJECT_ROOT / "submissions"
REPORTS_DIR = PROJECT_ROOT / "reports"


def load_jsonl(path):
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def normalize(text):
    return re.sub(r"\s+", " ", str(text or "")).strip()


def clean_join(value):
    if value is None:
        return ""
    if isinstance(value, list):
        return " ".join(clean_join(item) for item in value)
    return str(value)


def macro_f1(gold_labels, predicted_labels):
    labels = sorted(set(gold_labels) | set(predicted_labels))
    scores = []
    for label in labels:
        tp = sum(g == label and p == label for g, p in zip(gold_labels, predicted_labels))
        fp = sum(g != label and p == label for g, p in zip(gold_labels, predicted_labels))
        fn = sum(g == label and p != label for g, p in zip(gold_labels, predicted_labels))
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        scores.append(f1)
    return sum(scores) / len(scores)


def token_f1(prediction, gold):
    pred_tokens = normalize(prediction).lower().split()
    gold_tokens = normalize(gold).lower().split()
    if not pred_tokens and not gold_tokens:
        return 1.0
    if not pred_tokens or not gold_tokens:
        return 0.0
    matches = sum((Counter(pred_tokens) & Counter(gold_tokens)).values())
    if matches == 0:
        return 0.0
    precision = matches / len(pred_tokens)
    recall = matches / len(gold_tokens)
    return 2 * precision * recall / (precision + recall)


def write_csv_from_sample(sample_path, output_path, predictions, default_value):
    with sample_path.open(encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames
        rows = list(reader)

    id_col = fieldnames[0]
    pred_col = fieldnames[1]
    for row in rows:
        row[pred_col] = predictions.get(str(row[id_col]), default_value)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def run_task1():
    val = load_jsonl(TASK1_DATA / "val.jsonl")
    test = load_jsonl(TASK1_DATA / "test.jsonl")
    gold = [row["tags"][0] for row in val]
    predictions = ["passage"] * len(val)
    score = macro_f1(gold, predictions)

    test_predictions = {str(row["id"]): "passage" for row in test}
    output_path = SUBMISSIONS_DIR / "task1_official_naive_passage_submission.csv"
    write_csv_from_sample(
        TASK1_DATA / "sample_solution.csv",
        output_path,
        test_predictions,
        "passage",
    )
    return {
        "validation_macro_f1": score,
        "submission": str(output_path),
    }


def run_task2():
    val = load_jsonl(TASK2_DATA / "val.jsonl")
    test = load_jsonl(TASK2_DATA / "test.jsonl")
    scores = [
        token_f1(clean_join(row.get("targetTitle")), clean_join(row.get("spoiler")))
        for row in val
    ]
    mean_score = sum(scores) / len(scores)

    test_predictions = {
        str(row["id"]): normalize(clean_join(row.get("targetTitle"))) or "unknown"
        for row in test
    }
    output_path = SUBMISSIONS_DIR / "task2_official_naive_title_submission.csv"
    write_csv_from_sample(
        TASK2_DATA / "sample_solution.csv",
        output_path,
        test_predictions,
        "unknown",
    )
    return {
        "validation_token_f1": mean_score,
        "submission": str(output_path),
    }


def main():
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    results = {
        "task1_official_naive_passage": run_task1(),
        "task2_official_naive_title": run_task2(),
    }
    output_path = REPORTS_DIR / "official_naive_baseline_results.json"
    output_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))
    print("Wrote", output_path)


if __name__ == "__main__":
    main()
