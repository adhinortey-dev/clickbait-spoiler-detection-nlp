#!/usr/bin/env python3
"""Create local candidate submission CSVs from existing model outputs.

These candidates are designed for quick Kaggle submission without GPU training.
They use the current best Task 2 QA submission plus deterministic postprocessing
and hybrid fallbacks from the tuned TF-IDF extractor.
"""

import csv
import json
import re
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = Path("D:/mse641-clickbait-project")
UPLOAD_DIR = Path("D:/mse641-submissions-to-upload")
TASK1_DATA = DATA_ROOT / "task1" / "data"
TASK2_DATA = DATA_ROOT / "task2" / "data"

TASK1_BEST = UPLOAD_DIR / "task1_roberta_classifier_submission.csv"
TASK2_QA_BEST = UPLOAD_DIR / "task2_roberta_qa_trainval_submission.csv"


def load_jsonl(path):
    with path.open(encoding="utf-8") as file_obj:
        return [json.loads(line) for line in file_obj if line.strip()]


def load_prediction_csv(path):
    with path.open(encoding="utf-8", newline="") as file_obj:
        reader = csv.DictReader(file_obj)
        id_col = reader.fieldnames[0]
        pred_col = reader.fieldnames[1]
        return {str(row[id_col]): row[pred_col] for row in reader}


def normalize(text):
    text = re.sub(r"\s+", " ", str(text or "")).strip()
    text = re.sub(r"\s+([,.;:!?])", r"\1", text)
    text = text.strip(" \t\r\n")
    return text


def clean_join(value):
    if value is None:
        return ""
    if isinstance(value, list):
        return " ".join(clean_join(item) for item in value)
    return str(value)


def split_sentences(text):
    return [
        normalize(piece)
        for piece in re.split(r"(?<=[.!?])\s+|\n+", normalize(text))
        if normalize(piece)
    ]


def sentence_candidates(row, max_tokens=100):
    candidates = []
    for paragraph_index, paragraph in enumerate(row.get("targetParagraphs") or []):
        for sentence in split_sentences(paragraph):
            token_count = len(sentence.split())
            if 2 <= token_count <= max_tokens:
                candidates.append((sentence, paragraph_index))
    return candidates


def tuned_similarity_spoiler(row, target_length=22, max_tokens=100):
    candidates = sentence_candidates(row, max_tokens=max_tokens)
    if not candidates:
        return normalize(clean_join(row.get("targetTitle")) or clean_join(row.get("postText")))

    query = normalize(clean_join(row.get("postText")) + " " + clean_join(row.get("targetTitle")))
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
    best_candidate = candidates[0][0]
    for (sentence, paragraph_index), similarity in zip(candidates, similarities):
        sentence_terms = set(re.findall(r"[A-Za-z0-9][A-Za-z0-9'’%.-]*", sentence.lower()))
        overlap = len(query_terms & sentence_terms) / (len(query_terms) or 1)
        position_bonus = 0.08 / (paragraph_index + 1)
        length_penalty = abs(len(sentence_terms) - target_length) * 0.001
        score = similarity + 0.2 * overlap + position_bonus - length_penalty
        if best_score is None or score > best_score:
            best_score = score
            best_candidate = sentence
    return normalize(best_candidate)


def clean_qa_answer(answer):
    answer = normalize(answer)
    if len(answer) > 350:
        answer = answer[:350].rsplit(" ", 1)[0]
    return normalize(answer.strip("\"'“”‘’"))


def choose_variant(row, variant_name, qa_answer, spoiler_type):
    qa_answer = clean_qa_answer(qa_answer)
    qa_tokens = qa_answer.split()

    if variant_name == "qa_clean":
        return qa_answer or tuned_similarity_spoiler(row)

    if variant_name == "hybrid_type_v1":
        if spoiler_type == "passage" and len(qa_tokens) < 4:
            return tuned_similarity_spoiler(row, target_length=26, max_tokens=90)
        if spoiler_type == "multi" and len(qa_tokens) < 8:
            return tuned_similarity_spoiler(row, target_length=34, max_tokens=120)
        return qa_answer or tuned_similarity_spoiler(row)

    if variant_name == "hybrid_type_v2":
        if spoiler_type == "phrase":
            return qa_answer or tuned_similarity_spoiler(row, target_length=8, max_tokens=40)
        if spoiler_type == "passage":
            if len(qa_tokens) < 6 or len(qa_tokens) > 70:
                return tuned_similarity_spoiler(row, target_length=28, max_tokens=100)
        if spoiler_type == "multi":
            if len(qa_tokens) < 10:
                return tuned_similarity_spoiler(row, target_length=40, max_tokens=130)
        return qa_answer or tuned_similarity_spoiler(row)

    if variant_name == "hybrid_length_v1":
        if len(qa_tokens) <= 2:
            return tuned_similarity_spoiler(row, target_length=18, max_tokens=80)
        if len(qa_tokens) > 75:
            return tuned_similarity_spoiler(row, target_length=30, max_tokens=100)
        return qa_answer or tuned_similarity_spoiler(row)

    raise ValueError(f"Unknown variant: {variant_name}")


def write_submission(variant_name, rows, qa_predictions, type_predictions):
    output_path = UPLOAD_DIR / f"task2_{variant_name}_candidate_submission.csv"
    with output_path.open("w", encoding="utf-8", newline="") as file_obj:
        writer = csv.writer(file_obj)
        writer.writerow(["id", "spoiler"])
        for row in rows:
            row_id = str(row["id"])
            prediction = choose_variant(
                row,
                variant_name,
                qa_predictions.get(row_id, ""),
                type_predictions.get(row_id, ""),
            )
            writer.writerow([row_id, prediction or "unknown"])
    print("Wrote", output_path)


def main():
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    test_rows = load_jsonl(TASK2_DATA / "test.jsonl")
    qa_predictions = load_prediction_csv(TASK2_QA_BEST)
    type_predictions = load_prediction_csv(TASK1_BEST)

    for variant_name in [
        "qa_clean",
        "hybrid_type_v1",
        "hybrid_type_v2",
        "hybrid_length_v1",
    ]:
        write_submission(variant_name, test_rows, qa_predictions, type_predictions)


if __name__ == "__main__":
    main()
