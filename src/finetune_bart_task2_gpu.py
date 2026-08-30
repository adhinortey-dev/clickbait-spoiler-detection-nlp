#!/usr/bin/env python3
"""Fine-tune an encoder-decoder model for Task 2 spoiler generation.

This experiment is motivated by the seq2seq/BART/T5 course material. Unlike
extractive QA, a seq2seq model can output non-contiguous or multi-part spoilers,
which may help the `multi` cases where one contiguous span is too restrictive.
"""

import csv
import json
import os
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from datasets import Dataset
from transformers import (
    AutoModelForSeq2SeqLM,
    AutoTokenizer,
    DataCollatorForSeq2Seq,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
)


def resolve_root():
    configured = os.environ.get("PROJECT_ROOT")
    if configured:
        return Path(configured)
    local_root = Path(__file__).resolve().parents[1]
    if (local_root / "task2" / "data").exists():
        return local_root
    kaggle_root = Path("/kaggle/working")
    return kaggle_root if kaggle_root.exists() else local_root


ROOT = resolve_root()
TASK2_DATA = ROOT / "task2" / "data"
OUTPUT_DIR = ROOT / "models" / "task2_bart_spoiler_generator"
SUBMISSIONS_DIR = ROOT / "submissions"

MODEL_NAME = os.environ.get("MODEL_NAME", "facebook/bart-base")
MAX_SOURCE_LENGTH = int(os.environ.get("MAX_SOURCE_LENGTH", "768"))
MAX_TARGET_LENGTH = int(os.environ.get("MAX_TARGET_LENGTH", "96"))
TRAIN_ON_VAL = os.environ.get("TRAIN_ON_VAL", "0") == "1"


def normalize(text):
    return re.sub(r"\s+", " ", str(text or "")).strip()


def clean_join(value):
    if value is None:
        return ""
    if isinstance(value, list):
        return " ".join(clean_join(item) for item in value)
    return str(value)


def load_jsonl(path):
    with path.open(encoding="utf-8") as file_obj:
        return [json.loads(line) for line in file_obj if line.strip()]


def make_input(row):
    post = clean_join(row.get("postText"))
    title = clean_join(row.get("targetTitle"))
    description = clean_join(row.get("targetDescription"))
    article = clean_join(row.get("targetParagraphs"))
    return normalize(
        "generate spoiler: "
        + " post: " + post
        + " title: " + title
        + " description: " + description
        + " article: " + article
    )


def make_target(row):
    return normalize(clean_join(row.get("spoiler")))


def make_dataset(rows, include_targets=True):
    items = []
    for row in rows:
        item = {
            "id": str(row.get("id")),
            "source": make_input(row),
        }
        if include_targets:
            item["target"] = make_target(row)
            item["tag"] = (row.get("tags") or [""])[0]
        items.append(item)
    return Dataset.from_list(items)


def preprocess(batch, tokenizer, include_labels=True):
    model_inputs = tokenizer(
        batch["source"],
        max_length=MAX_SOURCE_LENGTH,
        truncation=True,
    )
    if include_labels:
        labels = tokenizer(
            text_target=batch["target"],
            max_length=MAX_TARGET_LENGTH,
            truncation=True,
        )
        model_inputs["labels"] = labels["input_ids"]
    return model_inputs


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


def train_model():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME)

    train_rows = load_jsonl(TASK2_DATA / "train.jsonl")
    val_rows = load_jsonl(TASK2_DATA / "val.jsonl")
    training_rows = train_rows + val_rows if TRAIN_ON_VAL else train_rows
    eval_rows = [] if TRAIN_ON_VAL else val_rows

    train_ds = make_dataset(training_rows)
    tokenized_train = train_ds.map(
        lambda batch: preprocess(batch, tokenizer, include_labels=True),
        batched=True,
        remove_columns=train_ds.column_names,
    )

    tokenized_eval = None
    if eval_rows:
        eval_ds = make_dataset(eval_rows)
        tokenized_eval = eval_ds.map(
            lambda batch: preprocess(batch, tokenizer, include_labels=True),
            batched=True,
            remove_columns=eval_ds.column_names,
        )

    args = Seq2SeqTrainingArguments(
        output_dir=str(OUTPUT_DIR),
        learning_rate=float(os.environ.get("LEARNING_RATE", "3e-5")),
        per_device_train_batch_size=int(os.environ.get("BATCH_SIZE", "2")),
        per_device_eval_batch_size=int(os.environ.get("EVAL_BATCH_SIZE", "4")),
        gradient_accumulation_steps=int(os.environ.get("GRAD_ACCUM", "4")),
        num_train_epochs=float(os.environ.get("EPOCHS", "3")),
        weight_decay=0.01,
        eval_strategy="epoch" if tokenized_eval is not None else "no",
        save_strategy="epoch",
        predict_with_generate=True,
        generation_max_length=MAX_TARGET_LENGTH,
        generation_num_beams=int(os.environ.get("NUM_BEAMS", "4")),
        logging_steps=50,
        fp16=torch.cuda.is_available(),
        report_to=[],
    )

    trainer = Seq2SeqTrainer(
        model=model,
        args=args,
        train_dataset=tokenized_train,
        eval_dataset=tokenized_eval,
        tokenizer=tokenizer,
        data_collator=DataCollatorForSeq2Seq(tokenizer, model=model),
    )

    trainer.train()
    trainer.save_model(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)
    return tokenizer, trainer


def generate_predictions(rows, tokenizer, model):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()

    predictions = []
    for row in rows:
        encoded = tokenizer(
            make_input(row),
            return_tensors="pt",
            max_length=MAX_SOURCE_LENGTH,
            truncation=True,
        ).to(device)
        with torch.no_grad():
            output_ids = model.generate(
                **encoded,
                max_length=MAX_TARGET_LENGTH,
                num_beams=int(os.environ.get("NUM_BEAMS", "4")),
                early_stopping=True,
            )
        predictions.append(normalize(tokenizer.decode(output_ids[0], skip_special_tokens=True)))
    return predictions


def evaluate_validation(tokenizer):
    if TRAIN_ON_VAL:
        print("Skipping validation evaluation because TRAIN_ON_VAL=1.")
        return

    model = AutoModelForSeq2SeqLM.from_pretrained(OUTPUT_DIR)
    val_rows = load_jsonl(TASK2_DATA / "val.jsonl")
    predictions = generate_predictions(val_rows, tokenizer, model)

    scores = []
    by_tag = defaultdict(list)
    for row, prediction in zip(val_rows, predictions):
        gold = make_target(row)
        score = token_f1(prediction, gold)
        scores.append(score)
        by_tag[(row.get("tags") or [""])[0]].append(score)

    print("Validation token F1:", round(float(np.mean(scores)), 4))
    print("By spoiler type:", {key: round(float(np.mean(value)), 4) for key, value in by_tag.items()})


def write_submission(tokenizer):
    model = AutoModelForSeq2SeqLM.from_pretrained(OUTPUT_DIR)
    test_rows = load_jsonl(TASK2_DATA / "test.jsonl")
    predictions = generate_predictions(test_rows, tokenizer, model)

    with (TASK2_DATA / "sample_solution.csv").open(encoding="utf-8", newline="") as file_obj:
        reader = csv.DictReader(file_obj)
        fieldnames = reader.fieldnames
        sample_rows = list(reader)

    id_col = fieldnames[0]
    pred_col = fieldnames[1]
    prediction_by_id = dict(zip([str(row["id"]) for row in test_rows], predictions))

    missing_ids = 0
    blank_predictions = 0
    for row in sample_rows:
        row_id = str(row[id_col])
        if row_id not in prediction_by_id:
            missing_ids += 1
            row[pred_col] = "unknown"
        else:
            row[pred_col] = prediction_by_id[row_id]
        if not row[pred_col]:
            blank_predictions += 1
            row[pred_col] = "unknown"

    SUBMISSIONS_DIR.mkdir(parents=True, exist_ok=True)
    suffix = "trainval" if TRAIN_ON_VAL else "train"
    output_path = SUBMISSIONS_DIR / f"task2_bart_generator_{suffix}_submission.csv"
    with output_path.open("w", encoding="utf-8", newline="") as file_obj:
        writer = csv.DictWriter(file_obj, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(sample_rows)

    print("Missing IDs:", missing_ids)
    print("Blank predictions fixed:", blank_predictions)
    print("Saved:", output_path)


def main():
    tokenizer, _ = train_model()
    evaluate_validation(tokenizer)
    write_submission(tokenizer)


if __name__ == "__main__":
    main()
