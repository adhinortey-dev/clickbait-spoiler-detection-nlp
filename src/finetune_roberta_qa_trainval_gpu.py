#!/usr/bin/env python3
"""Train final RoBERTa QA for Task 2 on train+validation QA examples.

This is the next leaderboard experiment after validating the original RoBERTa QA
setup. It uses all aligned labeled QA examples and can optionally use Task 1
spoiler-type predictions to choose different maximum answer lengths at inference.
"""

import csv
import json
import os
import re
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
OUTPUT_SUFFIX = os.environ.get("OUTPUT_SUFFIX", "trainval")
QA_DATA = ROOT / "task2" / "qa_data"
TASK2_DATA = ROOT / "task2" / "data"
OUTPUT_DIR = ROOT / "models" / f"task2_roberta_qa_{OUTPUT_SUFFIX}"
SUBMISSIONS_DIR = ROOT / "submissions"
REPORTS_DIR = ROOT / "reports"
MODEL_NAME = os.environ.get("MODEL_NAME", "deepset/roberta-base-squad2")
TASK1_PREDICTION_NAMES = (
    "task1_roberta_classifier_trainval_submission.csv",
    "task1_roberta_classifier_submission.csv",
)

TYPE_MAX_TOKENS = {
    "phrase": int(os.environ.get("PHRASE_MAX_TOKENS", "16")),
    "passage": int(os.environ.get("PASSAGE_MAX_TOKENS", "64")),
    "multi": int(os.environ.get("MULTI_MAX_TOKENS", "80")),
}
DEFAULT_MAX_TOKENS = int(os.environ.get("DEFAULT_MAX_TOKENS", "48"))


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
    with path.open(encoding="utf-8") as file_obj:
        return [json.loads(line) for line in file_obj if line.strip()]


def load_dataset(path):
    return Dataset.from_list(load_jsonl(path))


def preprocess_training_examples(examples, tokenizer):
    tokenized = tokenizer(
        [question.strip() for question in examples["question"]],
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

    for index, offsets in enumerate(offset_mapping):
        input_ids = tokenized["input_ids"][index]
        cls_index = input_ids.index(tokenizer.cls_token_id)
        sequence_ids = tokenized.sequence_ids(index)
        sample_index = sample_mapping[index]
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


def predict_answer(model, tokenizer, question, context, device, max_answer_tokens):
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
        context_indexes = [index for index, sid in enumerate(sequence_ids) if sid == 1]

        starts = sorted(context_indexes, key=lambda index: float(start_logits[index]), reverse=True)[:20]
        ends = sorted(context_indexes, key=lambda index: float(end_logits[index]), reverse=True)[:20]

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

    return normalize(best_answer[:350].rsplit(" ", 1)[0] if len(best_answer) > 350 else best_answer)


def fallback_answer(row):
    context = clean_join(row.get("targetParagraphs"))
    title = clean_join(row.get("targetTitle"))
    if title:
        return title
    sentences = re.split(r"(?<=[.!?])\s+", context)
    return normalize(sentences[0] if sentences else context[:200]) or "unknown"


def load_task1_predictions():
    search_dirs = [ROOT / "submissions", ROOT / "best_submissions"]
    prediction_path = next(
        (
            directory / name
            for directory in search_dirs
            for name in TASK1_PREDICTION_NAMES
            if (directory / name).exists()
        ),
        None,
    )
    if prediction_path is None:
        print("No Task 1 predictions found for type-aware inference.")
        return {}

    print("Using Task 1 predictions:", prediction_path)
    with prediction_path.open(encoding="utf-8", newline="") as file_obj:
        reader = csv.DictReader(file_obj)
        id_col = reader.fieldnames[0]
        pred_col = reader.fieldnames[1]
        return {str(row[id_col]): row[pred_col] for row in reader}


def train_model():
    print("Loading tokenizer/model:", MODEL_NAME)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForQuestionAnswering.from_pretrained(MODEL_NAME)

    train_ds = load_dataset(QA_DATA / "train_qa.jsonl")
    val_ds = load_dataset(QA_DATA / "val_qa.jsonl")
    all_ds = Dataset.from_list(list(train_ds) + list(val_ds))
    print("QA examples:", len(all_ds))

    tokenized = all_ds.map(
        lambda batch: preprocess_training_examples(batch, tokenizer),
        batched=True,
        remove_columns=all_ds.column_names,
    )

    args = TrainingArguments(
        output_dir=str(OUTPUT_DIR),
        learning_rate=float(os.environ.get("LEARNING_RATE", "2e-5")),
        per_device_train_batch_size=int(os.environ.get("BATCH_SIZE", "8")),
        num_train_epochs=float(os.environ.get("EPOCHS", "2")),
        weight_decay=0.01,
        save_strategy="epoch",
        logging_steps=50,
        fp16=torch.cuda.is_available(),
        report_to=[],
    )

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=tokenized,
        data_collator=DataCollatorWithPadding(tokenizer),
    )

    trainer.train()
    trainer.save_model(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)
    print("Saved model to:", OUTPUT_DIR)


def write_submission():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(OUTPUT_DIR)
    model = AutoModelForQuestionAnswering.from_pretrained(OUTPUT_DIR).to(device)
    model.eval()

    test_rows = load_jsonl(TASK2_DATA / "test.jsonl")
    task1_predictions = load_task1_predictions()

    with (TASK2_DATA / "sample_solution.csv").open(encoding="utf-8", newline="") as file_obj:
        reader = csv.DictReader(file_obj)
        fieldnames = reader.fieldnames
        sample_rows = list(reader)

    predictions = {}
    for index, row in enumerate(test_rows):
        row_id = str(row["id"])
        spoiler_type = task1_predictions.get(row_id, "")
        max_tokens = TYPE_MAX_TOKENS.get(spoiler_type, DEFAULT_MAX_TOKENS)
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
            print(f"Processed {index + 1}/{len(test_rows)}")

    id_col = fieldnames[0]
    pred_col = fieldnames[1]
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
    output_path = SUBMISSIONS_DIR / f"task2_roberta_qa_{OUTPUT_SUFFIX}_submission.csv"
    with output_path.open("w", encoding="utf-8", newline="") as file_obj:
        writer = csv.DictWriter(file_obj, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(sample_rows)

    print("Missing IDs:", missing_ids)
    print("Blank predictions fixed:", blank_predictions)
    print("Saved:", output_path)
    return output_path, {
        "missing_ids": missing_ids,
        "blank_predictions_fixed": blank_predictions,
    }


def write_run_metadata(submission_path, checks):
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    output_path = REPORTS_DIR / f"task2_roberta_qa_{OUTPUT_SUFFIX}_metadata.json"
    payload = {
        "task": "task2",
        "model_name": MODEL_NAME,
        "output_suffix": OUTPUT_SUFFIX,
        "submission_file": str(submission_path),
        "type_max_tokens": TYPE_MAX_TOKENS,
        "default_max_tokens": DEFAULT_MAX_TOKENS,
        **checks,
    }
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print("Saved metadata:", output_path)


def main():
    train_model()
    submission_path, checks = write_submission()
    write_run_metadata(submission_path, checks)


if __name__ == "__main__":
    main()
