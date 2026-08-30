#!/usr/bin/env python3
"""Run RoBERTa Task 1 seed trials and ensemble non-collapsed candidates.

This keeps the model family that already scored 0.74680, varies seed/training
only, saves per-run probabilities, and writes an averaged ensemble when enough
validation-quality runs are available.
"""

import csv
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np


def resolve_root():
    configured = os.environ.get("PROJECT_ROOT")
    if configured:
        return Path(configured)
    local_root = Path(__file__).resolve().parents[1]
    if (local_root / "task1" / "data").exists():
        return local_root
    return Path("/kaggle/working/project")


ROOT = resolve_root()
SRC = ROOT / "src"
REPORTS = ROOT / "reports"
SUBMISSIONS = ROOT / "submissions"
LABELS = ["multi", "passage", "phrase"]
F1_GATE = float(os.environ.get("TASK1_F1_GATE", "0.7289"))


def run_seed(seed):
    suffix = f"roberta_base_seed{seed}_val"
    env = os.environ.copy()
    env.update({
        "PROJECT_ROOT": str(ROOT),
        "MODEL_NAME": "roberta-base",
        "OUTPUT_SUFFIX": suffix,
        "EPOCHS": os.environ.get("EPOCHS", "4"),
        "LEARNING_RATE": os.environ.get("LEARNING_RATE", "2e-5"),
        "MAX_LENGTH": os.environ.get("MAX_LENGTH", "256"),
        "BATCH_SIZE": os.environ.get("BATCH_SIZE", "8"),
        "SEED": str(seed),
        "FP16": os.environ.get("FP16", "1"),
        "SAVE_PROBS": "1",
    })
    print(f"\n=== Task 1 RoBERTa seed {seed} ===")
    code = subprocess.run(
        [sys.executable, str(SRC / "finetune_task1_validation_candidate_gpu.py")],
        cwd=ROOT,
        env=env,
    ).returncode
    metrics_path = REPORTS / f"task1_{suffix}_metrics.json"
    if code != 0 or not metrics_path.exists():
        return None
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    return metrics


def read_probs(path):
    ids = []
    probs = []
    with path.open(encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            ids.append(str(row["id"]))
            probs.append([float(row[f"prob_{label}"]) for label in LABELS])
    return ids, np.array(probs, dtype=float)


def write_ensemble(metrics_list):
    accepted = [
        item for item in metrics_list
        if item and item.get("validation_macro_f1", 0.0) > F1_GATE
        and Path(item.get("probability_file", "")).exists()
    ]
    print("\nAccepted runs:", len(accepted))
    for item in accepted:
        print(item["output_suffix"], item["validation_macro_f1"])
    if len(accepted) < 2:
        print("Not writing ensemble: need at least two accepted runs.")
        return

    ids = None
    all_probs = []
    for item in accepted:
        run_ids, run_probs = read_probs(Path(item["probability_file"]))
        if ids is None:
            ids = run_ids
        elif ids != run_ids:
            raise ValueError("Probability files have different ID order.")
        all_probs.append(run_probs)

    mean_probs = np.mean(all_probs, axis=0)
    predictions = [LABELS[int(index)] for index in np.argmax(mean_probs, axis=1)]

    sample_path = ROOT / "task1" / "data" / "sample_solution.csv"
    with sample_path.open(encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames
        sample_rows = list(reader)

    pred_by_id = dict(zip(ids, predictions))
    id_col = fieldnames[0]
    pred_col = fieldnames[1]
    for row in sample_rows:
        row[pred_col] = pred_by_id.get(str(row[id_col]), "phrase")

    SUBMISSIONS.mkdir(parents=True, exist_ok=True)
    output_path = SUBMISSIONS / "task1_roberta_seed_ensemble_submission.csv"
    with output_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(sample_rows)
    print("Wrote ensemble:", output_path)


def main():
    REPORTS.mkdir(parents=True, exist_ok=True)
    seeds = [int(part) for part in os.environ.get("SEEDS", "13,21,42").split(",")]
    metrics = [run_seed(seed) for seed in seeds]
    summary_path = REPORTS / "task1_roberta_seed_sweep_summary.json"
    summary_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print("Wrote summary:", summary_path)
    write_ensemble(metrics)


if __name__ == "__main__":
    main()
