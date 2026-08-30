#!/usr/bin/env python3
"""Baseline systems for the MSE 641 clickbait project."""

import csv
import json
import re
from collections import Counter
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import Pipeline


PROJECT_ROOT = Path(__file__).resolve().parents[1]
TASK1_DATA = PROJECT_ROOT / "task1" / "data"
TASK2_DATA = PROJECT_ROOT / "task2" / "data"
SUBMISSIONS_DIR = PROJECT_ROOT / "submissions"


def load_jsonl(path):
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def clean_join(value):
    if value is None:
        return ""
    if isinstance(value, list):
        return " ".join(clean_join(item) for item in value)
    return str(value)


def make_features(example):
    fields = [
        clean_join(example.get("postText")),
        clean_join(example.get("targetTitle")),
        clean_join(example.get("targetDescription")),
        clean_join(example.get("targetKeywords")),
    ]
    return " [SEP] ".join(field for field in fields if field)


def train_task1():
    train = load_jsonl(TASK1_DATA / "train.jsonl")
    val = load_jsonl(TASK1_DATA / "val.jsonl")
    test = load_jsonl(TASK1_DATA / "test.jsonl")

    x_train = [make_features(row) for row in train]
    y_train = [row["tags"][0] for row in train]
    x_val = [make_features(row) for row in val]
    y_val = [row["tags"][0] for row in val]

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
    model.fit(x_train, y_train)

    val_predictions = model.predict(x_val)
    print("Task 1 validation accuracy:", round(accuracy_score(y_val, val_predictions), 4))
    print("Task 1 validation macro F1:", round(f1_score(y_val, val_predictions, average="macro"), 4))
    print("Task 1 label distribution:", dict(Counter(y_train)))

    test_predictions = model.predict([make_features(row) for row in test])
    SUBMISSIONS_DIR.mkdir(exist_ok=True)
    output_path = SUBMISSIONS_DIR / "task1_baseline_submission.csv"
    with output_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "spoilerType"])
        for row, prediction in zip(test, test_predictions):
            writer.writerow([row["id"], prediction])
    print("Wrote", output_path)


def normalize_text(text):
    return re.sub(r"\s+", " ", text or "").strip()


def first_sentence(text):
    text = normalize_text(text)
    if not text:
        return ""
    pieces = re.split(r"(?<=[.!?])\s+", text)
    return pieces[0].strip() if pieces else text


def task2_baseline_spoiler(example):
    paragraphs = example.get("targetParagraphs") or []
    post_text = normalize_text(clean_join(example.get("postText")))
    title = normalize_text(clean_join(example.get("targetTitle")))
    description = normalize_text(clean_join(example.get("targetDescription")))

    if paragraphs:
        first_paragraph = normalize_text(paragraphs[0])
        if first_paragraph and first_paragraph.lower() not in {post_text.lower(), title.lower()}:
            return first_sentence(first_paragraph)

    if description and description.lower() not in {post_text.lower(), title.lower()}:
        return first_sentence(description)

    for paragraph in paragraphs[1:]:
        candidate = first_sentence(paragraph)
        if candidate:
            return candidate

    return title or post_text


def token_f1(prediction, gold):
    pred_tokens = normalize_text(prediction).lower().split()
    gold_tokens = normalize_text(gold).lower().split()
    if not pred_tokens and not gold_tokens:
        return 1.0
    if not pred_tokens or not gold_tokens:
        return 0.0
    overlap = Counter(pred_tokens) & Counter(gold_tokens)
    matches = sum(overlap.values())
    if matches == 0:
        return 0.0
    precision = matches / len(pred_tokens)
    recall = matches / len(gold_tokens)
    return 2 * precision * recall / (precision + recall)


def run_task2():
    val = load_jsonl(TASK2_DATA / "val.jsonl")
    test = load_jsonl(TASK2_DATA / "test.jsonl")

    val_scores = []
    for row in val:
        prediction = task2_baseline_spoiler(row)
        gold = " ".join(row.get("spoiler") or [])
        val_scores.append(token_f1(prediction, gold))
    print("Task 2 validation token F1:", round(sum(val_scores) / len(val_scores), 4))

    SUBMISSIONS_DIR.mkdir(exist_ok=True)
    output_path = SUBMISSIONS_DIR / "task2_baseline_submission.csv"
    with output_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "spoiler"])
        for row in test:
            writer.writerow([row["id"], task2_baseline_spoiler(row)])
    print("Wrote", output_path)


def main():
    train_task1()
    run_task2()

    for path in [
        SUBMISSIONS_DIR / "task1_baseline_submission.csv",
        SUBMISSIONS_DIR / "task2_baseline_submission.csv",
    ]:
        df = pd.read_csv(path)
        print(path.name, df.shape, list(df.columns))


if __name__ == "__main__":
    main()
