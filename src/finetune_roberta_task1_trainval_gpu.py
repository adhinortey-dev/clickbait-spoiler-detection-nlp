#!/usr/bin/env python3
"""Train a final RoBERTa Task 1 classifier on train+validation data.

Use this after `finetune_roberta_task1_gpu.py` has confirmed the settings on the
validation split. The goal is a leaderboard submission that uses all available
labeled Task 1 data.
"""

import csv
import json
import os
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from datasets import Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
)


def resolve_root():
    configured = os.environ.get("PROJECT_ROOT")
    if configured:
        return Path(configured)
    local_root = Path(__file__).resolve().parents[1]
    if (local_root / "task1" / "data").exists():
        return local_root
    kaggle_root = Path("/kaggle/working")
    return kaggle_root if kaggle_root.exists() else local_root


ROOT = resolve_root()
TASK1_DATA = ROOT / "task1" / "data"
SUBMISSIONS_DIR = ROOT / "submissions"
MODEL_NAME = os.environ.get("MODEL_NAME", "roberta-base")
OUTPUT_SUFFIX = os.environ.get("OUTPUT_SUFFIX", "trainval")
OUTPUT_DIR = ROOT / "models" / f"task1_roberta_classifier_{OUTPUT_SUFFIX}"

LABELS = ["multi", "passage", "phrase"]
LABEL_TO_ID = {label: index for index, label in enumerate(LABELS)}
ID_TO_LABEL = {index: label for label, index in LABEL_TO_ID.items()}


def load_jsonl(path):
    with path.open(encoding="utf-8") as file_obj:
        return [json.loads(line) for line in file_obj if line.strip()]


def clean_join(value):
    if value is None:
        return ""
    if isinstance(value, list):
        return " ".join(clean_join(item) for item in value)
    return str(value)


def make_text(example):
    fields = [
        "post: " + clean_join(example.get("postText")),
        "title: " + clean_join(example.get("targetTitle")),
        "description: " + clean_join(example.get("targetDescription")),
        "keywords: " + clean_join(example.get("targetKeywords")),
    ]
    return " </s> ".join(field for field in fields if field.strip())


def make_dataset(rows, include_labels=True):
    items = []
    for row in rows:
        item = {"id": str(row.get("id")), "text": make_text(row)}
        if include_labels:
            item["label"] = LABEL_TO_ID[row["tags"][0]]
        items.append(item)
    return Dataset.from_list(items)


def tokenize_dataset(dataset, tokenizer):
    return dataset.map(
        lambda batch: tokenizer(batch["text"], truncation=True, max_length=256),
        batched=True,
    )


class WeightedTrainer(Trainer):
    def __init__(self, *args, class_weights=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.class_weights = class_weights

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        weights = self.class_weights.to(outputs.logits.device)
        loss = torch.nn.functional.cross_entropy(outputs.logits, labels, weight=weights)
        return (loss, outputs) if return_outputs else loss


def class_weights(rows):
    counts = Counter(row["tags"][0] for row in rows)
    total = sum(counts.values())
    weights = [total / (len(LABELS) * counts[label]) for label in LABELS]
    print("Label counts:", dict(counts))
    print("Class weights:", dict(zip(LABELS, [round(weight, 4) for weight in weights])))
    return torch.tensor(weights, dtype=torch.float)


def write_submission(predicted_labels, test_rows):
    with (TASK1_DATA / "sample_solution.csv").open(encoding="utf-8", newline="") as file_obj:
        reader = csv.DictReader(file_obj)
        fieldnames = reader.fieldnames
        sample_rows = list(reader)

    id_col = fieldnames[0]
    pred_col = fieldnames[1]
    prediction_by_id = dict(zip([str(row["id"]) for row in test_rows], predicted_labels))

    missing_ids = 0
    for row in sample_rows:
        row_id = str(row[id_col])
        if row_id not in prediction_by_id:
            missing_ids += 1
            row[pred_col] = "phrase"
        else:
            row[pred_col] = prediction_by_id[row_id]

    SUBMISSIONS_DIR.mkdir(parents=True, exist_ok=True)
    output_path = SUBMISSIONS_DIR / f"task1_roberta_classifier_{OUTPUT_SUFFIX}_submission.csv"
    with output_path.open("w", encoding="utf-8", newline="") as file_obj:
        writer = csv.DictWriter(file_obj, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(sample_rows)

    print("Missing IDs:", missing_ids)
    print("Saved:", output_path)


def main():
    train_rows = load_jsonl(TASK1_DATA / "train.jsonl")
    val_rows = load_jsonl(TASK1_DATA / "val.jsonl")
    test_rows = load_jsonl(TASK1_DATA / "test.jsonl")
    all_labeled = train_rows + val_rows

    print("Loading tokenizer/model:", MODEL_NAME)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=len(LABELS),
        id2label=ID_TO_LABEL,
        label2id=LABEL_TO_ID,
    )

    train_ds = tokenize_dataset(make_dataset(all_labeled), tokenizer)
    train_ds = train_ds.remove_columns(["id", "text"])

    args = TrainingArguments(
        output_dir=str(OUTPUT_DIR),
        learning_rate=float(os.environ.get("LEARNING_RATE", "2e-5")),
        per_device_train_batch_size=int(os.environ.get("BATCH_SIZE", "8")),
        num_train_epochs=float(os.environ.get("EPOCHS", "3")),
        weight_decay=0.01,
        save_strategy="epoch",
        logging_steps=50,
        fp16=torch.cuda.is_available(),
        report_to=[],
    )

    trainer = WeightedTrainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        data_collator=DataCollatorWithPadding(tokenizer),
        class_weights=class_weights(all_labeled),
    )

    trainer.train()
    trainer.save_model(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)

    test_ds = tokenize_dataset(make_dataset(test_rows, include_labels=False), tokenizer)
    test_ds_for_prediction = test_ds.remove_columns(["id", "text"])
    predictions = trainer.predict(test_ds_for_prediction).predictions
    predicted_labels = [ID_TO_LABEL[int(index)] for index in np.argmax(predictions, axis=-1)]
    write_submission(predicted_labels, test_rows)


if __name__ == "__main__":
    main()
