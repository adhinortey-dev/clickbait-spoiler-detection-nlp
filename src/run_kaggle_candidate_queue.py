#!/usr/bin/env python3
"""Run the next Kaggle GPU candidate queue and summarize output files.

This script is intentionally conservative: it runs a small number of high-value
experiments, continues if a large model fails from memory, and writes a concise
checklist of generated submissions.
"""

import csv
import json
import os
import subprocess
import sys
from pathlib import Path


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
SRC_DIR = ROOT / "src"
REPORTS_DIR = ROOT / "reports"
SUBMISSIONS_DIR = ROOT / "submissions"


TASK1_CANDIDATES = [
    {
        "name": "Task 1 DeBERTa-v3-base validation candidate",
        "script": "finetune_task1_validation_candidate_gpu.py",
        "env": {
            "MODEL_NAME": "microsoft/deberta-v3-base",
            "OUTPUT_SUFFIX": "deberta_v3_base_val",
            "EPOCHS": "4",
            "LEARNING_RATE": "1.5e-5",
            "MAX_LENGTH": "320",
            "SEED": "41",
        },
    },
    {
        "name": "Task 1 RoBERTa-base seed validation candidate",
        "script": "finetune_task1_validation_candidate_gpu.py",
        "env": {
            "MODEL_NAME": "roberta-base",
            "OUTPUT_SUFFIX": "roberta_base_seed13_val",
            "EPOCHS": "4",
            "LEARNING_RATE": "2e-5",
            "MAX_LENGTH": "256",
            "SEED": "13",
        },
    },
]


TASK2_CANDIDATES = [
    {
        "name": "Task 2 DeBERTa-v3-large QA train+validation candidate",
        "script": "finetune_roberta_qa_trainval_gpu.py",
        "env": {
            "MODEL_NAME": "deepset/deberta-v3-large-squad2",
            "OUTPUT_SUFFIX": "deberta_v3_large_trainval",
            "BATCH_SIZE": "2",
            "GRAD_ACCUM": "4",
            "EPOCHS": "2",
        },
    },
    {
        "name": "Task 2 RoBERTa QA train+validation length-retune candidate",
        "script": "finetune_roberta_qa_trainval_gpu.py",
        "env": {
            "MODEL_NAME": "deepset/roberta-base-squad2",
            "OUTPUT_SUFFIX": "trainval_len96",
            "BATCH_SIZE": "8",
            "EPOCHS": "2",
            "PHRASE_MAX_TOKENS": "20",
            "PASSAGE_MAX_TOKENS": "80",
            "MULTI_MAX_TOKENS": "96",
            "DEFAULT_MAX_TOKENS": "64",
        },
    },
]


def run_command(name, script, env_overrides):
    env = os.environ.copy()
    env["PROJECT_ROOT"] = str(ROOT)
    env.update(env_overrides)
    command = [sys.executable, str(SRC_DIR / script)]
    print("\n===", name, "===")
    print("Command:", " ".join(command))
    print("Overrides:", json.dumps(env_overrides, sort_keys=True))
    result = subprocess.run(command, cwd=ROOT, env=env)
    return result.returncode


def ensure_qa_data():
    train_qa = ROOT / "task2" / "qa_data" / "train_qa.jsonl"
    val_qa = ROOT / "task2" / "qa_data" / "val_qa.jsonl"
    if train_qa.exists() and val_qa.exists():
        print("QA data already exists.")
        return 0
    return run_command("Prepare Task 2 QA data", "prepare_qa_data.py", {})


def csv_shape(path):
    with path.open(encoding="utf-8", newline="") as file_obj:
        reader = csv.reader(file_obj)
        rows = list(reader)
    if not rows:
        return {"rows": 0, "columns": 0, "header": []}
    return {"rows": len(rows) - 1, "columns": len(rows[0]), "header": rows[0]}


def collect_outputs():
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    output = {
        "root": str(ROOT),
        "task1_best_to_beat_public": 0.78985,
        "task1_best_to_beat_validation_macro_f1": 0.7289,
        "task2_best_to_beat_public": 0.51294,
        "task1_metrics": [],
        "submissions": [],
    }

    for path in sorted(REPORTS_DIR.glob("task1_*_metrics.json")):
        output["task1_metrics"].append(json.loads(path.read_text(encoding="utf-8")))

    for path in sorted(SUBMISSIONS_DIR.glob("*submission.csv")):
        item = {"file": str(path), **csv_shape(path)}
        output["submissions"].append(item)

    summary_path = REPORTS_DIR / "candidate_queue_summary.json"
    summary_path.write_text(json.dumps(output, indent=2), encoding="utf-8")

    checklist_path = REPORTS_DIR / "candidate_submission_checklist.md"
    lines = [
        "# Candidate Submission Checklist",
        "",
        "Submit Task 1 candidates only if validation macro F1 is above 0.7289.",
        "Task 2 candidates need Kaggle submission to judge improvement over 0.51294.",
        "",
        "## Task 1 Validation Metrics",
        "",
    ]
    for item in output["task1_metrics"]:
        marker = "SUBMIT" if item["validation_macro_f1"] > 0.7289 else "DO NOT SUBMIT"
        lines.append(
            f"- {marker}: `{Path(item['submission_file']).name}` "
            f"macro_f1={item['validation_macro_f1']:.4f}, "
            f"accuracy={item['validation_accuracy']:.4f}, model={item['model_name']}"
        )

    lines.extend(["", "## Generated Submission Files", ""])
    for item in output["submissions"]:
        lines.append(
            f"- `{Path(item['file']).name}`: {item['rows']} rows, "
            f"{item['columns']} columns, header={item['header']}"
        )

    checklist_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\nWrote:", summary_path)
    print("Wrote:", checklist_path)


def main():
    failures = []
    for candidate in TASK1_CANDIDATES:
        code = run_command(candidate["name"], candidate["script"], candidate["env"])
        if code != 0:
            failures.append({"name": candidate["name"], "returncode": code})

    if ensure_qa_data() == 0:
        for candidate in TASK2_CANDIDATES:
            code = run_command(candidate["name"], candidate["script"], candidate["env"])
            if code != 0:
                failures.append({"name": candidate["name"], "returncode": code})
    else:
        failures.append({"name": "Prepare Task 2 QA data", "returncode": 1})

    collect_outputs()
    if failures:
        print("\nSome candidates failed; this is usually GPU memory or model availability:")
        print(json.dumps(failures, indent=2))
    print("\nDone. Check reports/candidate_submission_checklist.md.")


if __name__ == "__main__":
    main()
