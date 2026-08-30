#!/usr/bin/env python3
"""Supervised extractive ranker for Task 2 spoiler prediction."""

import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline


PROJECT_ROOT = Path(__file__).resolve().parents[1]
TASK2_DATA = PROJECT_ROOT / "task2" / "data"
SUBMISSIONS_DIR = PROJECT_ROOT / "submissions"


def load_jsonl(path):
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def normalize(text):
    return re.sub(r"\s+", " ", text or "").strip()


def clean_join(value):
    if value is None:
        return ""
    if isinstance(value, list):
        return " ".join(clean_join(item) for item in value)
    return str(value)


def tokens(text):
    return re.findall(r"[A-Za-z0-9][A-Za-z0-9'’%.-]*", normalize(text).lower())


def split_sentences(text):
    return [
        normalize(piece)
        for piece in re.split(r"(?<=[.!?])\s+|\n+", normalize(text))
        if normalize(piece)
    ]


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


def query_text(row):
    return normalize(clean_join(row.get("postText")) + " " + clean_join(row.get("targetTitle")))


def sentence_candidates(row):
    candidates = []
    for paragraph_index, paragraph in enumerate(row.get("targetParagraphs") or []):
        for sentence_index, sentence in enumerate(split_sentences(paragraph)):
            token_count = len(tokens(sentence))
            if 2 <= token_count <= 100:
                candidates.append({
                    "text": sentence,
                    "paragraph_index": paragraph_index,
                    "sentence_index": sentence_index,
                    "kind": "sentence",
                })
    return candidates


def base_similarity_scores(row, candidates):
    if not candidates:
        return []
    query = query_text(row)
    texts = [query] + [candidate["text"] for candidate in candidates]
    try:
        matrix = TfidfVectorizer(
            lowercase=True,
            stop_words="english",
            ngram_range=(1, 2),
            strip_accents="unicode",
        ).fit_transform(texts)
        return cosine_similarity(matrix[0:1], matrix[1:]).ravel().tolist()
    except ValueError:
        return [0.0] * len(candidates)


def handcrafted_features(row, candidate, similarity):
    query_terms = set(tokens(query_text(row)))
    candidate_terms = tokens(candidate["text"])
    candidate_set = set(candidate_terms)
    title_terms = set(tokens(clean_join(row.get("targetTitle"))))
    post_terms = set(tokens(clean_join(row.get("postText"))))
    text = candidate["text"]
    lower = text.lower()
    length = len(candidate_terms)
    paragraph_index = candidate["paragraph_index"]
    sentence_index = candidate["sentence_index"]

    return [
        similarity,
        len(query_terms & candidate_set) / (len(query_terms) or 1),
        len(title_terms & candidate_set) / (len(title_terms) or 1),
        len(post_terms & candidate_set) / (len(post_terms) or 1),
        1.0 / (paragraph_index + 1),
        1.0 / (sentence_index + 1),
        length,
        abs(length - 8),
        abs(length - 22),
        int(any(char.isdigit() for char in text)),
        int("%" in text),
        int("$" in text),
        int('"' in text or "“" in text or "”" in text),
        sum(1 for word in re.findall(r"\b[A-Z][A-Za-z]+\b", text)),
        int("because" in lower),
        int("according to" in lower),
        int("said" in lower),
        int("revealed" in lower),
    ]


def build_training_rows(examples):
    features = []
    labels = []
    groups = []
    best_possible_scores = []

    for row_index, row in enumerate(examples):
        candidates = sentence_candidates(row)
        similarities = base_similarity_scores(row, candidates)
        gold = " ".join(row.get("spoiler") or [])
        if not candidates:
            continue

        candidate_scores = [token_f1(candidate["text"], gold) for candidate in candidates]
        best_score = max(candidate_scores)
        best_possible_scores.append(best_score)

        for candidate, similarity, score in zip(candidates, similarities, candidate_scores):
            features.append(handcrafted_features(row, candidate, similarity))
            labels.append(int(score == best_score and best_score > 0))
            groups.append(row_index)

    return features, labels, groups, best_possible_scores


def choose_with_model(row, model):
    candidates = sentence_candidates(row)
    if not candidates:
        return normalize(clean_join(row.get("targetTitle")) or clean_join(row.get("postText")))
    similarities = base_similarity_scores(row, candidates)
    features = [
        handcrafted_features(row, candidate, similarity)
        for candidate, similarity in zip(candidates, similarities)
    ]
    if hasattr(model, "predict_proba"):
        scores = model.predict_proba(features)[:, 1]
    else:
        scores = model.decision_function(features)

    best_index = max(range(len(candidates)), key=lambda index: scores[index])
    return candidates[best_index]["text"]


def choose_tuned(row):
    candidates = sentence_candidates(row)
    if not candidates:
        return normalize(clean_join(row.get("targetTitle")) or clean_join(row.get("postText")))
    similarities = base_similarity_scores(row, candidates)
    best = None
    for candidate, similarity in zip(candidates, similarities):
        feature = handcrafted_features(row, candidate, similarity)
        score = feature[0] + 0.2 * feature[1] + 0.08 * feature[4] - 0.001 * feature[8]
        if best is None or score > best[0]:
            best = (score, candidate["text"])
    return best[1]


def evaluate_predictions(name, examples, prediction_fn):
    scores = []
    by_tag = defaultdict(list)
    for row in examples:
        prediction = prediction_fn(row)
        gold = " ".join(row.get("spoiler") or [])
        score = token_f1(prediction, gold)
        scores.append(score)
        by_tag[row["tags"][0]].append(score)
    average = sum(scores) / len(scores)
    print(name, round(average, 4), {key: round(sum(value) / len(value), 4) for key, value in by_tag.items()})
    return average


def write_submission(model):
    test = load_jsonl(TASK2_DATA / "test.jsonl")
    output_path = SUBMISSIONS_DIR / "task2_supervised_sentence_ranker_submission.csv"
    with output_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "spoiler"])
        for row in test:
            writer.writerow([row["id"], choose_with_model(row, model)])
    print("Wrote", output_path)


def main():
    train = load_jsonl(TASK2_DATA / "train.jsonl")
    val = load_jsonl(TASK2_DATA / "val.jsonl")
    x_train, y_train, _, train_oracle = build_training_rows(train)
    print("candidate rows", len(x_train), "positive", sum(y_train), "train oracle", round(sum(train_oracle) / len(train_oracle), 4))

    models = {
        "logreg": Pipeline([
            ("scale", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)),
        ]),
        "forest": RandomForestClassifier(n_estimators=200, min_samples_leaf=2, class_weight="balanced", random_state=42, n_jobs=1),
    }

    evaluate_predictions("tuned baseline", val, choose_tuned)
    best_name = None
    best_model = None
    best_score = -1.0
    for name, model in models.items():
        model.fit(x_train, y_train)
        score = evaluate_predictions(name, val, lambda row, fitted=model: choose_with_model(row, fitted))
        if score > best_score:
            best_name = name
            best_model = model
            best_score = score

    print("best", best_name, round(best_score, 4))
    write_submission(best_model)


if __name__ == "__main__":
    main()
