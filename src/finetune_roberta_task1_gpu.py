#!/usr/bin/env python3
"""Fine-tune RoBERTa for Task 1 spoiler-type classification on Kaggle GPU."""

import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from datasets import Dataset
from sklearn.metrics import accuracy_score, f1_score
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
)


ROOT = Path("/kaggle/working")
TASK1_DATA = ROOT / "task1" / "data"
OUTPUT_DIR = ROOT / "models" / "task1_roberta_classifier"
SUBMISSIONS_DIR = ROOT / "submissions"
MODEL_NAME = "roberta-base"

LABELS = ["multi", "passage", "phrase"]
LABEL_TO_ID = {label: index for index, label in enumerate(LABELS)}
ID_TO_LABEL = {index: label for label, index in LABEL_TO_ID.items()}


def load_jsonl(path):
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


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
        item = {
            "id": str(row.get("id")),
            "text": make_text(row),
        }
        if include_labels:
            item["label"] = LABEL_TO_ID[row["tags"][0]]
        items.append(item)
    return Dataset.from_list(items)


def tokenize_dataset(dataset, tokenizer):
    return dataset.map(
        lambda batch: tokenizer(
            batch["text"],
            truncation=True,
            max_length=256,
        ),
        batched=True,
    )


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=-1)
    y_true = [ID_TO_LABEL[int(label)] for label in labels]
    y_pred = [ID_TO_LABEL[int(pred)] for pred in predictions]
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, average="macro"),
    }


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
    weights = []
    for label in LABELS:
        weights.append(total / (len(LABELS) * counts[label]))
    print("Label counts:", dict(counts))
    print("Class weights:", dict(zip(LABELS, [round(weight, 4) for weight in weights])))
    return torch.tensor(weights, dtype=torch.float)


def train_and_write_submission():
    print("Loading data...")
    train_rows = load_jsonl(TASK1_DATA / "train.jsonl")
    val_rows = load_jsonl(TASK1_DATA / "val.jsonl")
    test_rows = load_jsonl(TASK1_DATA / "test.jsonl")

    print("Loading tokenizer/model:", MODEL_NAME)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=len(LABELS),
        id2label=ID_TO_LABEL,
        label2id=LABEL_TO_ID,
    )

    train_ds = tokenize_dataset(make_dataset(train_rows), tokenizer)
    val_ds = tokenize_dataset(make_dataset(val_rows), tokenizer)
    train_ds = train_ds.remove_columns(["id", "text"])
    val_ds = val_ds.remove_columns(["id", "text"])

    args = TrainingArguments(
        output_dir=str(OUTPUT_DIR),
        learning_rate=2e-5,
        per_device_train_batch_size=8,
        per_device_eval_batch_size=16,
        num_train_epochs=3,
        weight_decay=0.01,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="macro_f1",
        greater_is_better=True,
        logging_steps=50,
        fp16=torch.cuda.is_available(),
        report_to=[],
    )

    trainer = WeightedTrainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=DataCollatorWithPadding(tokenizer),
        compute_metrics=compute_metrics,
        class_weights=class_weights(train_rows),
    )

    print("Training...")
    trainer.train()
    metrics = trainer.evaluate()
    print("Final validation metrics:", metrics)

    trainer.save_model(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)
    print("Saved model to:", OUTPUT_DIR)

    test_ds = tokenize_dataset(make_dataset(test_rows, include_labels=False), tokenizer)
    test_ids = list(test_ds["id"])
    test_ds = test_ds.remove_columns(["id", "text"])
    predictions = trainer.predict(test_ds).predictions
    predicted_labels = [ID_TO_LABEL[int(index)] for index in np.argmax(predictions, axis=-1)]

    with (TASK1_DATA / "sample_solution.csv").open(encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames
        sample_rows = list(reader)

    id_col = fieldnames[0]
    pred_col = fieldnames[1]
    prediction_by_id = dict(zip(test_ids, predicted_labels))
    missing_ids = 0
    for row in sample_rows:
        row_id = str(row[id_col])
        if row_id not in prediction_by_id:
            missing_ids += 1
            row[pred_col] = "phrase"
        else:
            row[pred_col] = prediction_by_id[row_id]

    SUBMISSIONS_DIR.mkdir(parents=True, exist_ok=True)
    output_path = SUBMISSIONS_DIR / "task1_roberta_classifier_submission.csv"
    with output_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(sample_rows)

    print("Missing IDs:", missing_ids)
    print("Saved:", output_path)


if __name__ == "__main__":
    train_and_write_submission()
