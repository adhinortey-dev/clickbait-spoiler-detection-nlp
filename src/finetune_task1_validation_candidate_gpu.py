#!/usr/bin/env python3
"""Train a Task 1 candidate with validation selection before Kaggle submission.

Use this for stronger encoders or seed trials. It trains on `train.jsonl`, keeps
the best checkpoint by validation macro F1, then writes one test submission.
"""

import csv
import json
import os
import random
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
    set_seed,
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
REPORTS_DIR = ROOT / "reports"
MODEL_NAME = os.environ.get("MODEL_NAME", "microsoft/deberta-v3-base")
OUTPUT_SUFFIX = os.environ.get("OUTPUT_SUFFIX", "deberta_v3_base_val")
OUTPUT_DIR = ROOT / "models" / f"task1_{OUTPUT_SUFFIX}"
MAX_LENGTH = int(os.environ.get("MAX_LENGTH", "320"))
SEED = int(os.environ.get("SEED", "41"))
TEXT_MODE = os.environ.get("TEXT_MODE", "metadata")
NUM_PARAGRAPHS = int(os.environ.get("NUM_PARAGRAPHS", "2"))
PARAGRAPH_CHAR_LIMIT = int(os.environ.get("PARAGRAPH_CHAR_LIMIT", "1200"))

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


def paragraph_text(example):
    paragraphs = example.get("targetParagraphs") or []
    text = clean_join(paragraphs[:NUM_PARAGRAPHS])
    return text[:PARAGRAPH_CHAR_LIMIT]


def make_text(example):
    metadata_fields = [
        "post: " + clean_join(example.get("postText")),
        "title: " + clean_join(example.get("targetTitle")),
        "description: " + clean_join(example.get("targetDescription")),
        "keywords: " + clean_join(example.get("targetKeywords")),
    ]
    if TEXT_MODE == "post_title":
        fields = [
            "post: " + clean_join(example.get("postText")),
            "title: " + clean_join(example.get("targetTitle")),
        ]
    elif TEXT_MODE == "post_title_desc":
        fields = [
            "post: " + clean_join(example.get("postText")),
            "title: " + clean_join(example.get("targetTitle")),
            "description: " + clean_join(example.get("targetDescription")),
        ]
    elif TEXT_MODE.startswith("metadata_paragraphs"):
        fields = metadata_fields + ["article: " + paragraph_text(example)]
    else:
        fields = metadata_fields
    return " [SEP] ".join(field for field in fields if field.strip())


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
        lambda batch: tokenizer(batch["text"], truncation=True, max_length=MAX_LENGTH),
        batched=True,
    )


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=-1)
    y_true = [ID_TO_LABEL[int(label)] for label in labels]
    y_pred = [ID_TO_LABEL[int(prediction)] for prediction in predictions]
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
        if self.class_weights is None:
            loss = torch.nn.functional.cross_entropy(outputs.logits, labels)
        else:
            weights = self.class_weights.to(device=outputs.logits.device, dtype=outputs.logits.dtype)
            loss = torch.nn.functional.cross_entropy(outputs.logits, labels, weight=weights)
        return (loss, outputs) if return_outputs else loss


def class_weights(rows):
    counts = Counter(row["tags"][0] for row in rows)
    total = sum(counts.values())
    weights = [total / (len(LABELS) * counts[label]) for label in LABELS]
    print("Label counts:", dict(counts))
    print("Class weights:", dict(zip(LABELS, [round(weight, 4) for weight in weights])))
    return torch.tensor(weights, dtype=torch.float)


def write_submission(trainer, tokenizer, test_rows):
    test_ds = tokenize_dataset(make_dataset(test_rows, include_labels=False), tokenizer)
    test_ids = list(test_ds["id"])
    test_ds = test_ds.remove_columns(["id", "text"])
    predictions = trainer.predict(test_ds).predictions
    probabilities = torch.nn.functional.softmax(torch.tensor(predictions), dim=1).numpy()
    predicted_labels = [ID_TO_LABEL[int(index)] for index in np.argmax(probabilities, axis=-1)]

    with (TASK1_DATA / "sample_solution.csv").open(encoding="utf-8", newline="") as file_obj:
        reader = csv.DictReader(file_obj)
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
    output_path = SUBMISSIONS_DIR / f"task1_{OUTPUT_SUFFIX}_submission.csv"
    with output_path.open("w", encoding="utf-8", newline="") as file_obj:
        writer = csv.DictWriter(file_obj, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(sample_rows)

    print("Missing IDs:", missing_ids)
    print("Saved:", output_path)
    probability_path = None
    if os.environ.get("SAVE_PROBS", "0") == "1":
        probability_path = SUBMISSIONS_DIR / f"task1_{OUTPUT_SUFFIX}_probabilities.csv"
        with probability_path.open("w", encoding="utf-8", newline="") as file_obj:
            fieldnames = ["id"] + [f"prob_{label}" for label in LABELS] + ["prediction"]
            writer = csv.DictWriter(file_obj, fieldnames=fieldnames)
            writer.writeheader()
            for row_id, probs, prediction in zip(test_ids, probabilities, predicted_labels):
                writer.writerow({
                    "id": row_id,
                    "prediction": prediction,
                    **{f"prob_{label}": float(prob) for label, prob in zip(LABELS, probs)},
                })
        print("Saved probabilities:", probability_path)
    return output_path, probability_path, predicted_labels


def write_metrics(metrics, submission_path, probability_path, predicted_labels):
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    output_path = REPORTS_DIR / f"task1_{OUTPUT_SUFFIX}_metrics.json"
    counts = Counter(predicted_labels)
    payload = {
        "task": "task1",
        "model_name": MODEL_NAME,
        "output_suffix": OUTPUT_SUFFIX,
        "seed": SEED,
        "text_mode": TEXT_MODE,
        "num_paragraphs": NUM_PARAGRAPHS,
        "paragraph_char_limit": PARAGRAPH_CHAR_LIMIT,
        "max_length": MAX_LENGTH,
        "submission_file": str(submission_path),
        "probability_file": str(probability_path) if probability_path else "",
        "prediction_counts": dict(counts),
        "largest_prediction_share": max(counts.values()) / len(predicted_labels),
        "validation_accuracy": float(metrics.get("eval_accuracy", 0.0)),
        "validation_macro_f1": float(metrics.get("eval_macro_f1", 0.0)),
    }
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print("Saved metrics:", output_path)


def main():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    set_seed(SEED)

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

    train_ds = tokenize_dataset(make_dataset(train_rows), tokenizer).remove_columns(["id", "text"])
    val_ds = tokenize_dataset(make_dataset(val_rows), tokenizer).remove_columns(["id", "text"])

    args = TrainingArguments(
        output_dir=str(OUTPUT_DIR),
        learning_rate=float(os.environ.get("LEARNING_RATE", "1.5e-5")),
        per_device_train_batch_size=int(os.environ.get("BATCH_SIZE", "8")),
        per_device_eval_batch_size=int(os.environ.get("EVAL_BATCH_SIZE", "16")),
        gradient_accumulation_steps=int(os.environ.get("GRAD_ACCUM", "1")),
        num_train_epochs=float(os.environ.get("EPOCHS", "4")),
        warmup_ratio=float(os.environ.get("WARMUP_RATIO", "0.06")),
        weight_decay=float(os.environ.get("WEIGHT_DECAY", "0.01")),
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=int(os.environ.get("SAVE_TOTAL_LIMIT", "1")),
        load_best_model_at_end=True,
        metric_for_best_model="macro_f1",
        greater_is_better=True,
        logging_steps=50,
        fp16=os.environ.get("FP16", "0") == "1",
        report_to=[],
        seed=SEED,
        data_seed=SEED,
    )

    trainer = WeightedTrainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=DataCollatorWithPadding(tokenizer),
        compute_metrics=compute_metrics,
        class_weights=None if os.environ.get("USE_CLASS_WEIGHTS", "1") == "0" else class_weights(train_rows),
    )

    trainer.train()
    metrics = trainer.evaluate()
    print("Best validation-selected metrics:", metrics)
    trainer.save_model(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)
    submission_path, probability_path, predicted_labels = write_submission(trainer, tokenizer, test_rows)
    write_metrics(metrics, submission_path, probability_path, predicted_labels)


if __name__ == "__main__":
    main()
