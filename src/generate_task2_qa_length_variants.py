#!/usr/bin/env python3
"""Generate Task 2 QA decoding variants from an existing fine-tuned QA model."""

import csv
import os
from pathlib import Path

from finetune_roberta_qa_trainval_gpu import (
    DEFAULT_MAX_TOKENS,
    OUTPUT_DIR,
    ROOT,
    TASK2_DATA,
    TYPE_MAX_TOKENS,
    clean_join,
    fallback_answer,
    load_jsonl,
    load_task1_predictions,
    normalize,
    predict_answer,
)

import torch
from transformers import AutoModelForQuestionAnswering, AutoTokenizer


VARIANTS = {
    "deberta_large_len_default": {"phrase": 16, "passage": 64, "multi": 80, "default": 48},
    "deberta_large_len_short": {"phrase": 12, "passage": 48, "multi": 64, "default": 40},
    "deberta_large_len_wide": {"phrase": 20, "passage": 80, "multi": 112, "default": 64},
}


def model_dir():
    configured = os.environ.get("MODEL_DIR")
    if configured:
        return Path(configured)
    return OUTPUT_DIR


def write_variant(name, limits, model, tokenizer, device, test_rows, task1_predictions, sample_rows, fieldnames):
    predictions = {}
    for index, row in enumerate(test_rows):
        row_id = str(row["id"])
        spoiler_type = task1_predictions.get(row_id, "")
        max_tokens = limits.get(spoiler_type, limits["default"])
        prediction = predict_answer(
            model,
            tokenizer,
            clean_join(row.get("postText")),
            clean_join(row.get("targetParagraphs")),
            device,
            max_tokens,
        )
        predictions[row_id] = prediction or fallback_answer(row)
        if (index + 1) % 50 == 0:
            print(f"{name}: processed {index + 1}/{len(test_rows)}")

    output_rows = [dict(row) for row in sample_rows]
    id_col = fieldnames[0]
    pred_col = fieldnames[1]
    for row in output_rows:
        row[pred_col] = normalize(predictions.get(str(row[id_col]), "unknown")) or "unknown"

    output_path = ROOT / "submissions" / f"task2_qa_{name}_submission.csv"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as file_obj:
        writer = csv.DictWriter(file_obj, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(output_rows)
    print("Saved:", output_path)


def main():
    path = model_dir()
    if not path.exists():
        raise FileNotFoundError(f"Missing model directory: {path}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(path)
    model = AutoModelForQuestionAnswering.from_pretrained(path).to(device)
    model.eval()

    test_rows = load_jsonl(TASK2_DATA / "test.jsonl")
    task1_predictions = load_task1_predictions()
    if not task1_predictions:
        print("No Task 1 predictions found; variants will use default lengths.")

    with (TASK2_DATA / "sample_solution.csv").open(encoding="utf-8", newline="") as file_obj:
        reader = csv.DictReader(file_obj)
        fieldnames = reader.fieldnames
        sample_rows = list(reader)

    print("Base TYPE_MAX_TOKENS:", TYPE_MAX_TOKENS, "DEFAULT:", DEFAULT_MAX_TOKENS)
    for name, limits in VARIANTS.items():
        write_variant(name, limits, model, tokenizer, device, test_rows, task1_predictions, sample_rows, fieldnames)


if __name__ == "__main__":
    main()
