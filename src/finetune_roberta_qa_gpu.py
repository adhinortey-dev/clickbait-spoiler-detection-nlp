#!/usr/bin/env python3
"""Fine-tune a RoBERTa QA model for Task 2 on Kaggle GPU.

Run from /kaggle/working after the Task 2 data has been copied into:
  /kaggle/working/task2/data
and QA training data exists in:
  /kaggle/working/task2/qa_data
"""

import csv
import json
import re
from collections import Counter
from pathlib import Path

import torch
from datasets import Dataset
from transformers import (
    AutoModelForQuestionAnswering,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
)


ROOT = Path("/kaggle/working")
QA_DATA = ROOT / "task2" / "qa_data"
TASK2_DATA = ROOT / "task2" / "data"
OUTPUT_DIR = ROOT / "models" / "task2_roberta_qa"
SUBMISSIONS_DIR = ROOT / "submissions"
MODEL_NAME = "deepset/roberta-base-squad2"


def normalize(text):
    return re.sub(r"\s+", " ", str(text or "")).strip()


def clean_join(value):
    if value is None:
        return ""
    if isinstance(value, list):
        parts = []
        for item in value:
            if isinstance(item, list):
                parts.extend(str(x) for x in item)
            else:
                parts.append(str(item))
        return normalize(" ".join(parts))
    return normalize(value)


def load_jsonl(path):
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_dataset(path):
    return Dataset.from_list(load_jsonl(path))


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


def preprocess_training_examples(examples, tokenizer):
    tokenized = tokenizer(
        [q.strip() for q in examples["question"]],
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
            continue

        while token_start_index < len(offsets) and offsets[token_start_index][0] <= answer_start:
            token_start_index += 1
        start_positions.append(token_start_index - 1)

        while offsets[token_end_index][1] >= answer_end:
            token_end_index -= 1
        end_positions.append(token_end_index + 1)

    tokenized["start_positions"] = start_positions
    tokenized["end_positions"] = end_positions
    return tokenized


def predict_answer(model, tokenizer, question, context, device, max_answer_tokens=36):
    if not question.strip() or not context.strip():
        return ""

    encoding = tokenizer(
        question,
        context,
        truncation="only_second",
        max_length=384,
        stride=128,
        return_overflowing_tokens=True,
        return_offsets_mapping=True,
        padding="max_length",
        return_tensors="pt",
    )

    offset_mapping = encoding.pop("offset_mapping")
    encoding.pop("overflow_to_sample_mapping", None)
    sequence_ids_by_row = [
        encoding.sequence_ids(row_index)
        for row_index in range(encoding["input_ids"].shape[0])
    ]
    inputs = {key: value.to(device) for key, value in encoding.items()}

    with torch.no_grad():
        outputs = model(**inputs)

    best_score = -1e9
    best_answer = ""

    for row_index in range(inputs["input_ids"].shape[0]):
        start_logits = outputs.start_logits[row_index]
        end_logits = outputs.end_logits[row_index]
        sequence_ids = sequence_ids_by_row[row_index]
        offsets = offset_mapping[row_index].tolist()
        context_indexes = [i for i, sid in enumerate(sequence_ids) if sid == 1]

        starts = sorted(context_indexes, key=lambda i: float(start_logits[i]), reverse=True)[:12]
        ends = sorted(context_indexes, key=lambda i: float(end_logits[i]), reverse=True)[:12]

        for start_index in starts:
            for end_index in ends:
                if end_index < start_index:
                    continue
                if end_index - start_index + 1 > max_answer_tokens:
                    continue

                start_char = offsets[start_index][0]
                end_char = offsets[end_index][1]
                if end_char <= start_char:
                    continue

                answer = normalize(context[start_char:end_char])
                if not answer:
                    continue

                score = float(start_logits[start_index] + end_logits[end_index])
                if score > best_score:
                    best_score = score
                    best_answer = answer

    if len(best_answer) > 350:
        best_answer = best_answer[:350].rsplit(" ", 1)[0]
    return normalize(best_answer)


def fallback_answer(row):
    context = clean_join(row.get("targetParagraphs"))
    title = clean_join(row.get("targetTitle"))
    if title:
        return title
    sentences = re.split(r"(?<=[.!?])\s+", context)
    return normalize(sentences[0] if sentences else context[:200]) or "unknown"


def train_model():
    print("Loading tokenizer and model:", MODEL_NAME)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForQuestionAnswering.from_pretrained(MODEL_NAME)

    print("Loading QA data...")
    train_ds = load_dataset(QA_DATA / "train_qa.jsonl")
    val_ds = load_dataset(QA_DATA / "val_qa.jsonl")

    print("Tokenizing...")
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
        learning_rate=2e-5,
        per_device_train_batch_size=8,
        per_device_eval_batch_size=8,
        num_train_epochs=2,
        weight_decay=0.01,
        eval_strategy="epoch",
        save_strategy="epoch",
        logging_steps=50,
        fp16=torch.cuda.is_available(),
        report_to=[],
    )

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=tokenized_train,
        eval_dataset=tokenized_val,
        data_collator=DataCollatorWithPadding(tokenizer),
    )

    print("Training...")
    trainer.train()
    trainer.save_model(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)
    print("Saved model to:", OUTPUT_DIR)


def evaluate_validation():
    print("Evaluating validation token F1...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(OUTPUT_DIR)
    model = AutoModelForQuestionAnswering.from_pretrained(OUTPUT_DIR).to(device)
    model.eval()

    rows = load_jsonl(TASK2_DATA / "val.jsonl")
    scores = []
    for index, row in enumerate(rows):
        question = clean_join(row.get("postText"))
        context = clean_join(row.get("targetParagraphs"))
        prediction = predict_answer(model, tokenizer, question, context, device)
        if not prediction:
            prediction = fallback_answer(row)
        gold = clean_join(row.get("spoiler"))
        scores.append(token_f1(prediction, gold))
        if index < 3:
            print("example", index)
            print("prediction:", prediction)
            print("gold:", gold)
            print("f1:", round(scores[-1], 4))

    mean_f1 = sum(scores) / len(scores)
    print("Validation token F1:", round(mean_f1, 4))
    return mean_f1


def write_submission():
    print("Writing corrected submission...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(OUTPUT_DIR)
    model = AutoModelForQuestionAnswering.from_pretrained(OUTPUT_DIR).to(device)
    model.eval()

    test_rows = load_jsonl(TASK2_DATA / "test.jsonl")
    with (TASK2_DATA / "sample_solution.csv").open(encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames
        sample_rows = list(reader)

    id_col = fieldnames[0]
    pred_col = fieldnames[1]

    predictions = {}
    for index, row in enumerate(test_rows):
        row_id = str(row["id"])
        question = clean_join(row.get("postText"))
        context = clean_join(row.get("targetParagraphs"))
        prediction = predict_answer(model, tokenizer, question, context, device)
        if not prediction:
            prediction = fallback_answer(row)
        predictions[row_id] = prediction
        if (index + 1) % 50 == 0:
            print(f"Processed {index + 1}/{len(test_rows)}")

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

    SUBMISSIONS_DIR.mkdir(parents=True, exist_ok=True)
    output_path = SUBMISSIONS_DIR / "task2_roberta_qa_submission.csv"
    with output_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(sample_rows)

    print("Missing IDs:", missing_ids)
    print("Blank predictions fixed:", blank_predictions)
    print("Saved:", output_path)


def main():
    train_model()
    evaluate_validation()
    write_submission()


if __name__ == "__main__":
    main()
