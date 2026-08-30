#!/usr/bin/env python3
"""Improved submissions for the MSE 641 clickbait project."""

import csv
import json
import re
from collections import Counter
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.metrics.pairwise import cosine_similarity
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


def make_task1_features(example):
    fields = [
        clean_join(example.get("postText")),
        clean_join(example.get("targetTitle")),
        clean_join(example.get("targetDescription")),
        clean_join(example.get("targetKeywords")),
    ]
    return " [SEP] ".join(field for field in fields if field)


def task1_model():
    return Pipeline([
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


def write_task1_improved():
    train = load_jsonl(TASK1_DATA / "train.jsonl")
    val = load_jsonl(TASK1_DATA / "val.jsonl")
    test = load_jsonl(TASK1_DATA / "test.jsonl")

    validation_model = task1_model()
    validation_model.fit([make_task1_features(row) for row in train], [row["tags"][0] for row in train])
    val_predictions = validation_model.predict([make_task1_features(row) for row in val])
    val_labels = [row["tags"][0] for row in val]
    print("Task 1 validation accuracy:", round(accuracy_score(val_labels, val_predictions), 4))
    print("Task 1 validation macro F1:", round(f1_score(val_labels, val_predictions, average="macro"), 4))

    all_labeled = train + val
    final_model = task1_model()
    final_model.fit(
        [make_task1_features(row) for row in all_labeled],
        [row["tags"][0] for row in all_labeled],
    )
    test_predictions = final_model.predict([make_task1_features(row) for row in test])

    SUBMISSIONS_DIR.mkdir(exist_ok=True)
    output_path = SUBMISSIONS_DIR / "task1_trainval_tfidf_logreg_submission.csv"
    with output_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "spoilerType"])
        for row, prediction in zip(test, test_predictions):
            writer.writerow([row["id"], prediction])
    print("Wrote", output_path)


def normalize_text(text):
    return re.sub(r"\s+", " ", text or "").strip()


def split_sentences(text):
    text = normalize_text(text)
    if not text:
        return []
    return [
        normalize_text(piece)
        for piece in re.split(r"(?<=[.!?])\s+|\n+", text)
        if normalize_text(piece)
    ]


def spoiler_candidates(example):
    candidates = []
    for paragraph_index, paragraph in enumerate(example.get("targetParagraphs") or []):
        for sentence in split_sentences(paragraph):
            token_count = len(sentence.split())
            if 2 <= token_count <= 80:
                candidates.append((sentence, paragraph_index))
    return candidates


def choose_spoiler_by_similarity(example):
    candidates = spoiler_candidates(example)
    if not candidates:
        return normalize_text(clean_join(example.get("targetTitle")) or clean_join(example.get("postText")))

    query = normalize_text(
        clean_join(example.get("postText")) + " "
        + clean_join(example.get("targetTitle"))
    )
    texts = [query] + [candidate[0] for candidate in candidates]

    try:
        matrix = TfidfVectorizer(
            lowercase=True,
            stop_words="english",
            ngram_range=(1, 2),
            strip_accents="unicode",
        ).fit_transform(texts)
        similarities = cosine_similarity(matrix[0:1], matrix[1:]).ravel()
    except ValueError:
        similarities = [0.0] * len(candidates)

    best_index = max(
        range(len(candidates)),
        key=lambda index: (
            similarities[index],
            -candidates[index][1],
            -len(candidates[index][0]),
        ),
    )
    return candidates[best_index][0]


def choose_spoiler_by_tuned_similarity(example):
    candidates = spoiler_candidates(example)
    if not candidates:
        return normalize_text(clean_join(example.get("targetTitle")) or clean_join(example.get("postText")))

    query = normalize_text(
        clean_join(example.get("postText")) + " "
        + clean_join(example.get("targetTitle"))
    )
    query_terms = set(re.findall(r"[A-Za-z0-9][A-Za-z0-9'’%.-]*", query.lower()))
    texts = [query] + [candidate[0] for candidate in candidates]

    try:
        matrix = TfidfVectorizer(
            lowercase=True,
            stop_words="english",
            ngram_range=(1, 2),
            strip_accents="unicode",
        ).fit_transform(texts)
        similarities = cosine_similarity(matrix[0:1], matrix[1:]).ravel()
    except ValueError:
        similarities = [0.0] * len(candidates)

    best_score = None
    best_candidate = candidates[0]
    for candidate, similarity in zip(candidates, similarities):
        sentence, paragraph_index = candidate
        sentence_terms = set(re.findall(r"[A-Za-z0-9][A-Za-z0-9'’%.-]*", sentence.lower()))
        overlap = len(query_terms & sentence_terms) / (len(query_terms) or 1)
        position_bonus = 0.08 / (paragraph_index + 1)
        length_penalty = abs(len(sentence_terms) - 22) * 0.001
        score = similarity + 0.2 * overlap + position_bonus - length_penalty
        if best_score is None or score > best_score:
            best_score = score
            best_candidate = candidate

    return best_candidate[0]


def token_f1(prediction, gold):
    pred_tokens = normalize_text(prediction).lower().split()
    gold_tokens = normalize_text(gold).lower().split()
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


def write_task2_improved():
    val = load_jsonl(TASK2_DATA / "val.jsonl")
    test = load_jsonl(TASK2_DATA / "test.jsonl")

    scores = [
        token_f1(choose_spoiler_by_similarity(row), " ".join(row.get("spoiler") or []))
        for row in val
    ]
    print("Task 2 validation token F1:", round(sum(scores) / len(scores), 4))

    SUBMISSIONS_DIR.mkdir(exist_ok=True)
    output_path = SUBMISSIONS_DIR / "task2_similarity_extractive_submission.csv"
    with output_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "spoiler"])
        for row in test:
            writer.writerow([row["id"], choose_spoiler_by_similarity(row)])
    print("Wrote", output_path)

    tuned_scores = [
        token_f1(choose_spoiler_by_tuned_similarity(row), " ".join(row.get("spoiler") or []))
        for row in val
    ]
    print("Task 2 tuned validation token F1:", round(sum(tuned_scores) / len(tuned_scores), 4))

    tuned_output_path = SUBMISSIONS_DIR / "task2_tuned_similarity_extractive_submission.csv"
    with tuned_output_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "spoiler"])
        for row in test:
            writer.writerow([row["id"], choose_spoiler_by_tuned_similarity(row)])
    print("Wrote", tuned_output_path)


def main():
    write_task1_improved()
    write_task2_improved()


if __name__ == "__main__":
    main()
