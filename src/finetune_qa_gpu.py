#!/usr/bin/env python3
"""GPU fine-tuning script for Task 2 extractive QA.

Run this in Kaggle Notebook or Google Colab with GPU enabled.
"""

import csv
import json
import re
from pathlib import Path

import numpy as np
import torch
from datasets import Dataset
from transformers import (
    AutoModelForQuestionAnswering,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
)


ROOT = Path(".")
QA_DATA = ROOT / "task2" / "qa_data"
TASK2_DATA = ROOT / "task2" / "data"
OUTPUT_DIR = ROOT / "models" / "task2_finetuned_qa"
SUBMISSIONS_DIR = ROOT / "submissions"
MODEL_NAME = "distilbert-base-cased-distilled-squad"


def normalize(text):
    return re.sub(r"\s+", " ", text or "").strip()


def clean_join(value):
    if value is None:
        return ""
    if isinstance(value, list):
        return " ".join(clean_join(item) for item in value)
    return str(value)


def load_jsonl(path):
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def load_dataset(path):
    return Dataset.from_list(load_jsonl(path))


def preprocess_training_examples(examples, tokenizer):
    questions = [q.strip() for q in examples["question"]]
    tokenized = tokenizer(
        questions,
        examples["context"],
        truncation="only_second",
        max_length=384,
        stride=128,
        return_overflowing_tokens=True,
        return_offsets_mapping=True,
        padding="max_length",
    )

    sample_mapping = tokenized.pop("overflow_to_sample_mapping")
    offset_mapping = tokenized.pop("offset_mapping")
    start_positions = []
    end_positions = []

    for i, offsets in enumerate(offset_mapping):
        input_ids = tokenized["input_ids"][i]
        cls_index = input_ids.index(tokenizer.cls_token_id)
        sequence_ids = tokenized.sequence_ids(i)
        sample_index = sample_mapping[i]
        answers = examples["answers"][sample_index]
        answer_start = answers["answer_start"][0]
        answer_text = answers["text"][0]
        answer_end = answer_start + len(answer_text)

        token_start_index = 0
        while sequence_ids[token_start_index] != 1:
            token_start_index += 1
        token_end_index = len(input_ids) - 1
        while sequence_ids[token_end_index] != 1:
            token_end_index -= 1

        if offsets[token_start_index][0] > answer_start or offsets[token_end_index][1] < answer_end:
            start_positions.append(cls_index)
            end_positions.append(cls_index)
        else:
            while token_start_index < len(offsets) and offsets[token_start_index][0] <= answer_start:
                token_start_index += 1
            start_positions.append(token_start_index - 1)

            while offsets[token_end_index][1] >= answer_end:
                token_end_index -= 1
            end_positions.append(token_end_index + 1)

    tokenized["start_positions"] = start_positions
    tokenized["end_positions"] = end_positions
    return tokenized


def predict_answer(model, tokenizer, question, context, device):
    encoding = tokenizer(
        question,
        context,
        return_tensors="pt",
        truncation="only_second",
        max_length=384,
        stride=128,
        return_overflowing_tokens=True,
        return_offsets_mapping=True,
        padding="max_length",
    )
    offsets = encoding.pop("offset_mapping")
    encoding.pop("overflow_to_sample_mapping", None)
    sequence_ids_by_row = [
        encoding.sequence_ids(row_index)
        for row_index in range(encoding["input_ids"].shape[0])
    ]
    inputs = {key: value.to(device) for key, value in encoding.items()}

    best_score = None
    best_answer = ""
    with torch.no_grad():
        outputs = model(**inputs)

    for row_index in range(inputs["input_ids"].shape[0]):
        sequence_ids = sequence_ids_by_row[row_index]
        context_indexes = [i for i, sid in enumerate(sequence_ids) if sid == 1]
        starts = sorted(context_indexes, key=lambda i: float(outputs.start_logits[row_index][i]), reverse=True)[:10]
        ends = sorted(context_indexes, key=lambda i: float(outputs.end_logits[row_index][i]), reverse=True)[:10]
        for start in starts:
            for end in ends:
                if end < start or end - start > 60:
                    continue
                score = float(outputs.start_logits[row_index][start] + outputs.end_logits[row_index][end])
                start_char = offsets[row_index][start][0].item()
                end_char = offsets[row_index][end][1].item()
                answer = normalize(context[start_char:end_char])
                if answer and (best_score is None or score > best_score):
                    best_score = score
                    best_answer = answer
    return best_answer


def train():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForQuestionAnswering.from_pretrained(MODEL_NAME)

    train_ds = load_dataset(QA_DATA / "train_qa.jsonl")
    val_ds = load_dataset(QA_DATA / "val_qa.jsonl")
    tokenized_train = train_ds.map(
        lambda batch: preprocess_training_examples(batch, tokenizer),
        batched=True,
        remove_columns=train_ds.column_names,
    )
    tokenized_val = val_ds.map(
        lambda batch: preprocess_training_examples(batch, tokenizer),
        batched=True,
        remove_columns=val_ds.column_names,
    )

    args = TrainingArguments(
        output_dir=str(OUTPUT_DIR),
        learning_rate=3e-5,
        per_device_train_batch_size=8,
        per_device_eval_batch_size=8,
        num_train_epochs=2,
        weight_decay=0.01,
        eval_strategy="epoch",
        save_strategy="epoch",
        logging_steps=50,
        fp16=torch.cuda.is_available(),
    )
    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=tokenized_train,
        eval_dataset=tokenized_val,
        data_collator=DataCollatorWithPadding(tokenizer),
    )
    trainer.train()
    trainer.save_model(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)


def write_submission():
    tokenizer = AutoTokenizer.from_pretrained(OUTPUT_DIR)
    model = AutoModelForQuestionAnswering.from_pretrained(OUTPUT_DIR)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()

    test_rows = load_jsonl(TASK2_DATA / "test.jsonl")
    sample_path = TASK2_DATA / "sample_solution.csv"
    sample_rows = []
    with sample_path.open(encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames
        sample_rows = list(reader)

    id_col = fieldnames[0]
    pred_col = fieldnames[1]
    predictions = {}

    SUBMISSIONS_DIR.mkdir(exist_ok=True)
    output_path = SUBMISSIONS_DIR / "task2_finetuned_qa_submission_v2.csv"

    for row in test_rows:
        row_id = str(row["id"])
        question = clean_join(row.get("postText"))
        context = clean_join(row.get("targetParagraphs"))
        answer = predict_answer(model, tokenizer, question, context, device)
        if not answer:
            answer = normalize(clean_join(row.get("targetTitle")) or question)
        predictions[row_id] = answer

    missing_ids = 0
    blank_predictions = 0
    for row in sample_rows:
        row_id = str(row[id_col])
        if row_id not in predictions:
            missing_ids += 1
            row[pred_col] = "unknown"
        else:
            row[pred_col] = normalize(predictions[row_id])
        if not row[pred_col]:
            blank_predictions += 1
            row[pred_col] = "unknown"

    with output_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(sample_rows)

    print("Wrote", output_path)
    print("Missing IDs:", missing_ids)
    print("Blank predictions fixed:", blank_predictions)


def main():
    train()
    write_submission()


if __name__ == "__main__":
    main()
