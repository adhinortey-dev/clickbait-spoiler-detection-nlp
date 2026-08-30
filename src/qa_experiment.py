#!/usr/bin/env python3
"""Transformer QA experiment for Task 2."""

import json
import re
from collections import Counter
from pathlib import Path

import torch
from transformers import AutoModelForQuestionAnswering, AutoTokenizer


PROJECT_ROOT = Path(__file__).resolve().parents[1]
TASK2_DATA = PROJECT_ROOT / "task2" / "data"
SUBMISSIONS_DIR = PROJECT_ROOT / "submissions"


def normalize_text(text):
    return re.sub(r"\s+", " ", text or "").strip()


def clean_join(value):
    if value is None:
        return ""
    if isinstance(value, list):
        return " ".join(clean_join(item) for item in value)
    return str(value)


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


def load_jsonl(path):
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f]


class QAModel:
    def __init__(self, model_name="distilbert-base-cased-distilled-squad"):
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForQuestionAnswering.from_pretrained(model_name)
        self.model.eval()

    def answer(self, question, context):
        inputs = self.tokenizer(
            question,
            context,
            return_tensors="pt",
            truncation="only_second",
            max_length=384,
            stride=96,
            return_overflowing_tokens=True,
            return_offsets_mapping=True,
            padding=True,
        )
        offset_mapping = inputs.pop("offset_mapping")
        inputs.pop("overflow_to_sample_mapping", None)

        best = {"score": None, "answer": ""}
        with torch.no_grad():
            outputs = self.model(**inputs)

        for row_index in range(inputs["input_ids"].shape[0]):
            start_logits = outputs.start_logits[row_index]
            end_logits = outputs.end_logits[row_index]
            sequence_ids = inputs.sequence_ids(row_index)
            context_indexes = [i for i, sid in enumerate(sequence_ids) if sid == 1]
            if not context_indexes:
                continue

            start_candidates = sorted(
                context_indexes,
                key=lambda i: float(start_logits[i]),
                reverse=True,
            )[:8]
            end_candidates = sorted(
                context_indexes,
                key=lambda i: float(end_logits[i]),
                reverse=True,
            )[:8]

            for start in start_candidates:
                for end in end_candidates:
                    if end < start or end - start > 50:
                        continue
                    start_char = offset_mapping[row_index][start][0].item()
                    end_char = offset_mapping[row_index][end][1].item()
                    answer = normalize_text(context[start_char:end_char])
                    if not answer:
                        continue
                    score = float(start_logits[start] + end_logits[end])
                    if best["score"] is None or score > best["score"]:
                        best = {"score": score, "answer": answer}

        return best["answer"]


def main():
    val = load_jsonl(TASK2_DATA / "val.jsonl")
    qa = QAModel()
    scores = []
    by_tag = {}

    for index, row in enumerate(val):
        question = clean_join(row.get("postText"))
        context = clean_join(row.get("targetParagraphs"))
        prediction = qa.answer(question, context)
        gold = " ".join(row.get("spoiler") or [])
        score = token_f1(prediction, gold)
        scores.append(score)
        by_tag.setdefault(row["tags"][0], []).append(score)
        if index < 5:
            print("example", index)
            print("question:", question)
            print("prediction:", prediction)
            print("gold:", gold)
            print("f1:", round(score, 4))

    print("QA validation token F1:", round(sum(scores) / len(scores), 4))
    for tag, tag_scores in by_tag.items():
        print(tag, round(sum(tag_scores) / len(tag_scores), 4))


def write_submission():
    test = load_jsonl(TASK2_DATA / "test.jsonl")
    qa = QAModel()
    SUBMISSIONS_DIR.mkdir(exist_ok=True)
    output_path = SUBMISSIONS_DIR / "task2_distilbert_qa_submission.csv"
    with output_path.open("w", encoding="utf-8", newline="") as f:
        f.write("id,spoiler\n")
        for row in test:
            question = clean_join(row.get("postText"))
            context = clean_join(row.get("targetParagraphs"))
            prediction = qa.answer(question, context)
            if not prediction:
                prediction = normalize_text(clean_join(row.get("targetTitle")) or question)
            escaped = prediction.replace('"', '""')
            f.write(f'{row["id"]},"{escaped}"\n')
    print("Wrote", output_path)


if __name__ == "__main__":
    main()
    write_submission()
