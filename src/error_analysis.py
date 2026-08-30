#!/usr/bin/env python3
"""Generate qualitative error-analysis files for the final report."""

import csv
import json
import re
from collections import Counter
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.pipeline import Pipeline


PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPORTS_DIR = PROJECT_ROOT / "reports"
TASK1_DATA = PROJECT_ROOT / "task1" / "data"
TASK2_DATA = PROJECT_ROOT / "task2" / "data"


def load_jsonl(path):
    with path.open(encoding="utf-8") as file_obj:
        return [json.loads(line) for line in file_obj if line.strip()]


def clean_join(value):
    if value is None:
        return ""
    if isinstance(value, list):
        return " ".join(clean_join(item) for item in value)
    return str(value)


def normalize(text):
    return re.sub(r"\s+", " ", str(text or "")).strip()


def make_task1_features(example):
    fields = [
        clean_join(example.get("postText")),
        clean_join(example.get("targetTitle")),
        clean_join(example.get("targetDescription")),
        clean_join(example.get("targetKeywords")),
    ]
    return " [SEP] ".join(field for field in fields if field)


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


def write_task1_error_examples():
    train_rows = load_jsonl(TASK1_DATA / "train.jsonl")
    val_rows = load_jsonl(TASK1_DATA / "val.jsonl")

    model = Pipeline([
        ("tfidf", TfidfVectorizer(
            lowercase=True,
            ngram_range=(1, 2),
            min_df=2,
            max_features=50000,
            strip_accents="unicode",
        )),
        ("clf", LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            solver="lbfgs",
            random_state=42,
        )),
    ])

    train_labels = [row["tags"][0] for row in train_rows]
    val_labels = [row["tags"][0] for row in val_rows]
    model.fit([make_task1_features(row) for row in train_rows], train_labels)
    predictions = model.predict([make_task1_features(row) for row in val_rows])
    macro_f1 = f1_score(val_labels, predictions, average="macro")

    examples = []
    for row, gold, predicted in zip(val_rows, val_labels, predictions):
        if gold == predicted:
            continue
        examples.append({
            "id": row.get("id", row.get("uuid", "")),
            "gold": gold,
            "predicted": predicted,
            "post": normalize(clean_join(row.get("postText")))[:180],
            "title": normalize(clean_join(row.get("targetTitle")))[:180],
        })

    output_path = REPORTS_DIR / "task1_error_examples.csv"
    with output_path.open("w", encoding="utf-8", newline="") as file_obj:
        writer = csv.DictWriter(file_obj, fieldnames=["id", "gold", "predicted", "post", "title"])
        writer.writeheader()
        writer.writerows(examples[:25])

    return macro_f1, len(examples), output_path


def write_task2_error_examples():
    val_rows = load_jsonl(TASK2_DATA / "val.jsonl")
    predictions_path = REPORTS_DIR / "qa_val_predictions.json"
    predictions = json.loads(predictions_path.read_text(encoding="utf-8"))
    if len(predictions) != len(val_rows):
        raise ValueError("Saved Task 2 predictions do not align with validation rows.")

    rows = []
    scores = []
    for row, prediction in zip(val_rows, predictions):
        gold = clean_join(row.get("spoiler"))
        score = token_f1(prediction, gold)
        scores.append(score)
        if score >= 0.6:
            continue

        pred_len = len(normalize(prediction).split())
        gold_len = len(normalize(gold).split())
        if pred_len < max(1, gold_len * 0.5):
            issue = "too short"
        elif pred_len > max(2, gold_len * 1.8):
            issue = "too long"
        elif score == 0:
            issue = "wrong span"
        else:
            issue = "partial overlap"

        rows.append({
            "id": row.get("id", row.get("uuid", "")),
            "spoiler_type": (row.get("tags") or [""])[0],
            "issue": issue,
            "token_f1": round(score, 4),
            "post": normalize(clean_join(row.get("postText")))[:180],
            "prediction": normalize(prediction)[:220],
            "gold": normalize(gold)[:220],
        })

    rows.sort(key=lambda item: item["token_f1"])
    output_path = REPORTS_DIR / "task2_error_examples.csv"
    with output_path.open("w", encoding="utf-8", newline="") as file_obj:
        writer = csv.DictWriter(
            file_obj,
            fieldnames=["id", "spoiler_type", "issue", "token_f1", "post", "prediction", "gold"],
        )
        writer.writeheader()
        writer.writerows(rows[:30])

    return sum(scores) / len(scores), len(rows), output_path


def main():
    REPORTS_DIR.mkdir(exist_ok=True)
    task1_f1, task1_error_count, task1_path = write_task1_error_examples()
    task2_f1, task2_error_count, task2_path = write_task2_error_examples()
    print(f"Task 1 TF-IDF validation macro F1: {task1_f1:.4f}")
    print(f"Task 1 validation errors written: {task1_error_count} -> {task1_path}")
    print(f"Task 2 saved QA validation token F1: {task2_f1:.4f}")
    print(f"Task 2 low-overlap examples written: {task2_error_count} -> {task2_path}")


if __name__ == "__main__":
    main()
