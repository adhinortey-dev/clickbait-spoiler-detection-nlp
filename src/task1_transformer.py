#!/usr/bin/env python3
"""DistilBERT classifier experiment for Task 1 spoiler type prediction."""

import csv
import json
from pathlib import Path

import torch
from sklearn.metrics import accuracy_score, classification_report, f1_score
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSequenceClassification, BertTokenizer


PROJECT_ROOT = Path(__file__).resolve().parents[1]
TASK1_DATA = PROJECT_ROOT / "task1" / "data"
SUBMISSIONS_DIR = PROJECT_ROOT / "submissions"
MODEL_DIR = PROJECT_ROOT / "models" / "task1_bert_tiny"

LABELS = ["multi", "passage", "phrase"]
LABEL_TO_ID = {label: index for index, label in enumerate(LABELS)}
ID_TO_LABEL = {index: label for label, index in LABEL_TO_ID.items()}


def load_jsonl(path):
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def clean_join(value):
    if value is None:
        return ""
    if isinstance(value, list):
        return " ".join(clean_join(item) for item in value)
    return str(value)


def make_text(example):
    post = clean_join(example.get("postText"))
    title = clean_join(example.get("targetTitle"))
    description = clean_join(example.get("targetDescription"))
    keywords = clean_join(example.get("targetKeywords"))
    return f"post: {post} title: {title} description: {description} keywords: {keywords}"


class ClickbaitDataset(Dataset):
    def __init__(self, examples, tokenizer, include_labels=True):
        self.examples = examples
        self.tokenizer = tokenizer
        self.include_labels = include_labels

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, index):
        example = self.examples[index]
        encoded = self.tokenizer(
            make_text(example),
            truncation=True,
            max_length=160,
            padding="max_length",
            return_tensors="pt",
        )
        item = {key: value.squeeze(0) for key, value in encoded.items()}
        if self.include_labels:
            item["labels"] = torch.tensor(LABEL_TO_ID[example["tags"][0]], dtype=torch.long)
        return item


def evaluate(model, loader, device):
    model.eval()
    predictions = []
    labels = []
    total_loss = 0.0
    with torch.no_grad():
        for batch in loader:
            batch = {key: value.to(device) for key, value in batch.items()}
            outputs = model(**batch)
            total_loss += float(outputs.loss)
            predictions.extend(torch.argmax(outputs.logits, dim=-1).cpu().tolist())
            labels.extend(batch["labels"].cpu().tolist())

    predicted_labels = [ID_TO_LABEL[index] for index in predictions]
    gold_labels = [ID_TO_LABEL[index] for index in labels]
    return {
        "loss": total_loss / max(len(loader), 1),
        "accuracy": accuracy_score(gold_labels, predicted_labels),
        "macro_f1": f1_score(gold_labels, predicted_labels, average="macro"),
        "predicted_labels": predicted_labels,
        "gold_labels": gold_labels,
    }


def train():
    model_name = "google/bert_uncased_L-2_H-128_A-2"
    tokenizer = BertTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=len(LABELS),
        id2label=ID_TO_LABEL,
        label2id=LABEL_TO_ID,
    )

    train_examples = load_jsonl(TASK1_DATA / "train.jsonl")
    val_examples = load_jsonl(TASK1_DATA / "val.jsonl")

    train_loader = DataLoader(
        ClickbaitDataset(train_examples, tokenizer),
        batch_size=16,
        shuffle=True,
    )
    val_loader = DataLoader(
        ClickbaitDataset(val_examples, tokenizer),
        batch_size=32,
        shuffle=False,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5)

    best_f1 = -1.0
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    for epoch in range(4):
        model.train()
        running_loss = 0.0
        for step, batch in enumerate(train_loader, start=1):
            batch = {key: value.to(device) for key, value in batch.items()}
            optimizer.zero_grad()
            outputs = model(**batch)
            outputs.loss.backward()
            optimizer.step()
            running_loss += float(outputs.loss)
            if step % 100 == 0:
                print(f"epoch={epoch + 1} step={step} loss={running_loss / step:.4f}")

        metrics = evaluate(model, val_loader, device)
        print(
            f"epoch={epoch + 1} val_loss={metrics['loss']:.4f} "
            f"accuracy={metrics['accuracy']:.4f} macro_f1={metrics['macro_f1']:.4f}"
        )
        print(classification_report(metrics["gold_labels"], metrics["predicted_labels"]))

        if metrics["macro_f1"] > best_f1:
            best_f1 = metrics["macro_f1"]
            model.save_pretrained(MODEL_DIR)
            tokenizer.save_pretrained(MODEL_DIR)
            print("saved", MODEL_DIR)


def write_submission():
    tokenizer = BertTokenizer.from_pretrained(MODEL_DIR)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR)
    test_examples = load_jsonl(TASK1_DATA / "test.jsonl")
    test_loader = DataLoader(
        ClickbaitDataset(test_examples, tokenizer, include_labels=False),
        batch_size=32,
        shuffle=False,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()
    predictions = []
    with torch.no_grad():
        for batch in test_loader:
            batch = {key: value.to(device) for key, value in batch.items()}
            outputs = model(**batch)
            predictions.extend(torch.argmax(outputs.logits, dim=-1).cpu().tolist())

    SUBMISSIONS_DIR.mkdir(exist_ok=True)
    output_path = SUBMISSIONS_DIR / "task1_distilbert_submission.csv"
    with output_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "spoilerType"])
        for example, prediction in zip(test_examples, predictions):
            writer.writerow([example["id"], ID_TO_LABEL[prediction]])
    print("Wrote", output_path)


def main():
    train()
    write_submission()


if __name__ == "__main__":
    main()
