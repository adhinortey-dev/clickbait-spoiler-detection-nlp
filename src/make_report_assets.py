#!/usr/bin/env python3
"""Generate lightweight report tables and SVG figures."""

import csv
import html
import json
import os
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
from sklearn.pipeline import Pipeline


PROJECT_ROOT = Path(os.environ.get("PROJECT_ROOT", Path(__file__).resolve().parents[1]))
REPORTS_DIR = Path(os.environ.get("REPORTS_DIR", PROJECT_ROOT / "reports"))
TASK1_DATA = PROJECT_ROOT / "task1" / "data"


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


def write_results_summary():
    rows = [
        ["Task", "Method", "Validation Metric", "Validation Score", "Kaggle Public Score", "Submission File"],
        ["Task 1", "TF-IDF + Logistic Regression baseline", "Macro F1", "0.5957", "0.57960", "task1_baseline_submission.csv"],
        ["Task 1", "TF-IDF + Logistic Regression trained on train+validation", "Macro F1", "0.5957", "0.59700", "task1_trainval_tfidf_logreg_submission.csv"],
        ["Task 1", "Tiny BERT classifier", "Macro F1", "0.4239", "", "task1_bert_tiny_submission.csv"],
        ["Task 1", "Fine-tuned RoBERTa classifier", "Macro F1", "0.7195", "0.74680", "task1_roberta_classifier_submission.csv"],
        ["Task 1", "Fine-tuned RoBERTa classifier trained on train+validation", "Public leaderboard", "", "0.70536", "task1_roberta_classifier_trainval_submission.csv"],
        ["Task 1", "Fine-tuned RoBERTa-base classifier seed 21 validation-selected", "Macro F1", "0.7289", "0.77073", "task1_roberta_base_seed21_val_submission.csv"],
        ["Task 1", "RoBERTa-base seed 21 plus RoBERTa-large phrase-only selective correction at confidence 0.60", "Public leaderboard", "", "0.78985", "task1_phrase_only_conf60_submission.csv"],
        ["Task 1", "RoBERTa-base seed 21 conf60 anchor plus seed-33 passage threshold correction", "Public leaderboard", "", "0.79373", "task1_roberta_base_seed33_lr2e5_epochs5_anchor_conf60_passage_thr90_submission.csv"],
        ["Task 1", "RoBERTa-base seed 21 anchor plus seed-33 passage and multi threshold corrections", "Public leaderboard", "", "0.79958", "task1_best079373_plus_seed33_multi_thr90_submission.csv"],
        ["Task 1", "RoBERTa-base seed 21 anchor plus seed-33 corrections with id325 rollback", "Public leaderboard", "", "0.80188", "task1_best079958_without_id325_submission.csv"],
        ["Task 1", "RoBERTa-base seed 21 anchor plus seed-33 corrections with id373 passage add-on", "Public leaderboard", "", "0.80577", "task1_best080188_plus_passage_id373_submission.csv"],
        ["Task 1", "RoBERTa-base seed 21 anchor plus seed-33 corrections with id0 phrase add-on", "Public leaderboard", "", "0.80820", "task1_best080577_plus_phrase_id0_submission.csv"],
        ["Task 1", "RoBERTa-base seed 21 anchor plus seed-33 corrections with id0 and id38 phrase add-ons", "Public leaderboard", "", "0.81229", "task1_best081229_plus_phrase_id38_submission.csv"],
        ["Task 2", "First useful sentence extractor", "Token F1", "0.0919", "0.10420", "task2_baseline_submission.csv"],
        ["Task 2", "TF-IDF similarity extractor", "Token F1", "0.1263", "0.14040", "task2_similarity_extractive_submission.csv"],
        ["Task 2", "Tuned TF-IDF extractive ranker", "Token F1", "0.1403", "0.16630", "task2_tuned_similarity_extractive_submission.csv"],
        ["Task 2", "DistilBERT QA extractor", "Token F1", "0.2124", "0.14940", "task2_distilbert_qa_submission.csv"],
        ["Task 2", "Hybrid QA + tuned extractor", "Token F1", "0.1868", "0.16420", "task2_hybrid_phraseqa_tuned_submission.csv"],
        ["Task 2", "Fine-tuned DistilBERT QA extractor", "Eval loss", "1.4860", "0.28990", "task2_finetuned_qa_submission_v2.csv"],
        ["Task 2", "Fine-tuned RoBERTa QA extractor", "Token F1", "0.4517", "0.45070", "task2_roberta_qa_submission.csv"],
        ["Task 2", "Fine-tuned RoBERTa QA extractor trained on train+validation", "Public leaderboard", "", "0.48369", "task2_roberta_qa_trainval_submission.csv"],
        ["Task 2", "Fine-tuned DeBERTa-v3-large QA extractor trained on train+validation", "Public leaderboard", "", "0.51294", "task2_roberta_qa_deberta_v3_large_trainval_submission.csv"],
    ]
    path = REPORTS_DIR / "results_summary.csv"
    with path.open("w", encoding="utf-8", newline="") as f:
        csv.writer(f).writerows(rows)
    print("Wrote", path)


def write_task1_confusion_matrix():
    train = load_jsonl(TASK1_DATA / "train.jsonl")
    val = load_jsonl(TASK1_DATA / "val.jsonl")
    labels = ["multi", "passage", "phrase"]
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
    model.fit([make_task1_features(row) for row in train], [row["tags"][0] for row in train])
    predictions = model.predict([make_task1_features(row) for row in val])
    gold = [row["tags"][0] for row in val]
    matrix = confusion_matrix(gold, predictions, labels=labels)

    csv_path = REPORTS_DIR / "task1_confusion_matrix.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["gold\\predicted"] + labels)
        for label, row in zip(labels, matrix):
            writer.writerow([label] + list(row))
    print("Wrote", csv_path)

    write_confusion_svg(labels, matrix, REPORTS_DIR / "task1_confusion_matrix.svg")


def write_confusion_svg(labels, matrix, path):
    cell = 90
    left = 120
    top = 80
    width = left + cell * len(labels) + 40
    height = top + cell * len(labels) + 70
    max_value = max(max(row) for row in matrix) or 1
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        '<text x="20" y="30" font-family="Arial" font-size="20" font-weight="bold">Task 1 Validation Confusion Matrix</text>',
        f'<text x="{left + cell}" y="{height - 20}" font-family="Arial" font-size="14">Predicted label</text>',
        f'<text x="20" y="{top + cell}" font-family="Arial" font-size="14" transform="rotate(-90 20,{top + cell})">Gold label</text>',
    ]
    for i, label in enumerate(labels):
        x = left + i * cell + cell / 2
        parts.append(f'<text x="{x}" y="{top - 15}" text-anchor="middle" font-family="Arial" font-size="13">{html.escape(label)}</text>')
        y = top + i * cell + cell / 2 + 5
        parts.append(f'<text x="{left - 15}" y="{y}" text-anchor="end" font-family="Arial" font-size="13">{html.escape(label)}</text>')

    for row_index, row in enumerate(matrix):
        for col_index, value in enumerate(row):
            intensity = int(235 - 170 * (value / max_value))
            color = f"rgb({intensity},{intensity},{255})"
            x = left + col_index * cell
            y = top + row_index * cell
            parts.append(f'<rect x="{x}" y="{y}" width="{cell}" height="{cell}" fill="{color}" stroke="#444"/>')
            parts.append(f'<text x="{x + cell / 2}" y="{y + cell / 2 + 6}" text-anchor="middle" font-family="Arial" font-size="18">{int(value)}</text>')
    parts.append("</svg>")
    path.write_text("\n".join(parts), encoding="utf-8")
    print("Wrote", path)


def write_scores_svg():
    rows = [
        ("Task 1 baseline", 0.57960, "#4e79a7"),
        ("Task 1 TF-IDF train+val", 0.59700, "#59a14f"),
        ("Task 1 RoBERTa initial", 0.74680, "#8cd17d"),
        ("Task 1 RoBERTa seed 21", 0.77073, "#86bc86"),
        ("Task 1 phrase correction", 0.78985, "#3f8f3f"),
        ("Task 1 passage correction", 0.79373, "#1f6f2f"),
        ("Task 1 multi correction", 0.79958, "#0f4f1f"),
        ("Task 1 rollback", 0.80188, "#083f18"),
        ("Task 1 passage id373", 0.80577, "#032f10"),
        ("Task 1 phrase id0", 0.80820, "#001f08"),
        ("Task 1 final phrase id38", 0.81229, "#001500"),
        ("Task 2 baseline", 0.10420, "#f28e2b"),
        ("Task 2 tuned TF-IDF", 0.16630, "#e15759"),
        ("Task 2 DistilBERT QA", 0.28990, "#b07aa1"),
        ("Task 2 RoBERTa QA", 0.45070, "#76b7b2"),
        ("Task 2 RoBERTa QA train+val", 0.48369, "#499894"),
        ("Task 2 DeBERTa-v3-large QA", 0.51294, "#2b7b76"),
    ]
    width = 760
    height = 575
    left = 170
    top = 55
    bar_height = 38
    gap = 24
    max_score = 0.80
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        '<text x="20" y="30" font-family="Arial" font-size="20" font-weight="bold">Kaggle Public Score Progress</text>',
    ]
    for index, (label, score, color) in enumerate(rows):
        y = top + index * (bar_height + gap)
        bar_width = int((width - left - 100) * score / max_score)
        parts.append(f'<text x="{left - 15}" y="{y + 25}" text-anchor="end" font-family="Arial" font-size="14">{html.escape(label)}</text>')
        parts.append(f'<rect x="{left}" y="{y}" width="{bar_width}" height="{bar_height}" fill="{color}"/>')
        parts.append(f'<text x="{left + bar_width + 10}" y="{y + 25}" font-family="Arial" font-size="14">{score:.5f}</text>')
    parts.append(f'<line x1="{left}" y1="{height - 45}" x2="{width - 70}" y2="{height - 45}" stroke="#444"/>')
    parts.append(f'<text x="{left}" y="{height - 20}" font-family="Arial" font-size="12">0.00</text>')
    parts.append(f'<text x="{width - 95}" y="{height - 20}" font-family="Arial" font-size="12">0.80</text>')
    parts.append("</svg>")
    path = REPORTS_DIR / "kaggle_score_progress.svg"
    path.write_text("\n".join(parts), encoding="utf-8")
    print("Wrote", path)


def main():
    REPORTS_DIR.mkdir(exist_ok=True)
    write_results_summary()
    write_task1_confusion_matrix()
    write_scores_svg()


if __name__ == "__main__":
    main()
