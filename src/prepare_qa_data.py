#!/usr/bin/env python3
"""Prepare SQuAD-style QA data for Task 2 fine-tuning."""

import json
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
TASK2_DATA = PROJECT_ROOT / "task2" / "data"
OUTPUT_DIR = PROJECT_ROOT / "task2" / "qa_data"


def load_jsonl(path):
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def clean_join(value):
    if value is None:
        return ""
    if isinstance(value, list):
        return " ".join(clean_join(item) for item in value)
    return str(value)


def make_context(row):
    return clean_join(row.get("targetParagraphs"))


def find_answer_start(context, spoiler_text):
    if not spoiler_text:
        return None
    index = context.find(spoiler_text)
    if index >= 0:
        return index
    lower_index = context.lower().find(spoiler_text.lower())
    if lower_index >= 0:
        return lower_index
    return None


def convert_split(split_name):
    rows = load_jsonl(TASK2_DATA / f"{split_name}.jsonl")
    examples = []
    skipped = 0

    for index, row in enumerate(rows):
        context = make_context(row)
        question = clean_join(row.get("postText"))
        spoilers = row.get("spoiler") or []
        spoiler_text = clean_join(spoilers)

        # Use the first spoiler span for extractive QA training. Multi-spoiler
        # examples are imperfectly represented, but still useful as training signal.
        first_spoiler = clean_join(spoilers[0]) if spoilers else spoiler_text
        answer_start = find_answer_start(context, first_spoiler)
        if answer_start is None:
            answer_start = find_answer_start(context, spoiler_text)
            answer_text = spoiler_text
        else:
            answer_text = first_spoiler

        if answer_start is None:
            skipped += 1
            continue

        examples.append({
            "id": str(row.get("id", row.get("uuid", index))),
            "title": clean_join(row.get("targetTitle")),
            "context": context,
            "question": question,
            "answers": {
                "text": [answer_text],
                "answer_start": [answer_start],
            },
            "spoiler_type": (row.get("tags") or [""])[0],
        })

    return examples, skipped


def write_jsonl(path, examples):
    with path.open("w", encoding="utf-8") as f:
        for example in examples:
            f.write(json.dumps(example, ensure_ascii=False) + "\n")


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    summary = {}
    for split_name in ["train", "val"]:
        examples, skipped = convert_split(split_name)
        output_path = OUTPUT_DIR / f"{split_name}_qa.jsonl"
        write_jsonl(output_path, examples)
        summary[split_name] = {
            "written": len(examples),
            "skipped_no_exact_answer": skipped,
            "output": str(output_path),
        }
        print(split_name, summary[split_name])

    summary_path = OUTPUT_DIR / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("Wrote", summary_path)


if __name__ == "__main__":
    main()
