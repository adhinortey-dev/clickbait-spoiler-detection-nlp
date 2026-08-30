#!/usr/bin/env python3
"""Run targeted Task 1 text-input trials around the current best seed.

The best public Task 1 score so far came from RoBERTa-base seed 21. This
runner keeps that model family fixed and tests whether article paragraph
context improves validation macro F1 before a Kaggle submission is made.
"""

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
    return Path("/kaggle/working/project")


ROOT = resolve_root()
SRC = ROOT / "src"
REPORTS = ROOT / "reports"
VALIDATION_TARGET = float(os.environ.get("TASK1_VALIDATION_TARGET", "0.7289"))


DEFAULT_CONFIGS = [
    {
        "name": "metadata_seed21",
        "text_mode": "metadata",
        "seed": "21",
        "max_length": "256",
        "num_paragraphs": "0",
        "paragraph_char_limit": "0",
    },
    {
        "name": "post_title_desc_seed21",
        "text_mode": "post_title_desc",
        "seed": "21",
        "max_length": "192",
        "num_paragraphs": "0",
        "paragraph_char_limit": "0",
    },
    {
        "name": "metadata_para1_seed21",
        "text_mode": "metadata_paragraphs",
        "seed": "21",
        "max_length": "320",
        "num_paragraphs": "1",
        "paragraph_char_limit": "800",
    },
    {
        "name": "metadata_para2_seed21",
        "text_mode": "metadata_paragraphs",
        "seed": "21",
        "max_length": "384",
        "num_paragraphs": "2",
        "paragraph_char_limit": "1200",
    },
]


def selected_configs():
    requested = os.environ.get("TASK1_TEXT_CONFIGS", "").strip()
    if not requested:
        return DEFAULT_CONFIGS
    wanted = {part.strip() for part in requested.split(",") if part.strip()}
    configs = [config for config in DEFAULT_CONFIGS if config["name"] in wanted]
    if not configs:
        raise ValueError(f"No known config selected from TASK1_TEXT_CONFIGS={requested!r}")
    return configs


def run_config(config):
    suffix = f"roberta_{config['name']}"
    env = os.environ.copy()
    env.update({
        "PROJECT_ROOT": str(ROOT),
        "MODEL_NAME": os.environ.get("MODEL_NAME", "roberta-base"),
        "OUTPUT_SUFFIX": suffix,
        "TEXT_MODE": config["text_mode"],
        "NUM_PARAGRAPHS": config["num_paragraphs"],
        "PARAGRAPH_CHAR_LIMIT": config["paragraph_char_limit"],
        "SEED": config["seed"],
        "MAX_LENGTH": config["max_length"],
        "EPOCHS": os.environ.get("EPOCHS", "4"),
        "LEARNING_RATE": os.environ.get("LEARNING_RATE", "2e-5"),
        "BATCH_SIZE": os.environ.get("BATCH_SIZE", "8"),
        "EVAL_BATCH_SIZE": os.environ.get("EVAL_BATCH_SIZE", "16"),
        "GRAD_ACCUM": os.environ.get("GRAD_ACCUM", "1"),
        "FP16": os.environ.get("FP16", "1"),
        "SAVE_PROBS": "1",
    })
    if int(config["max_length"]) > 256:
        env["BATCH_SIZE"] = os.environ.get("LONG_BATCH_SIZE", "4")
        env["GRAD_ACCUM"] = os.environ.get("LONG_GRAD_ACCUM", "2")

    print(f"\n=== Task 1 text config: {config['name']} ===")
    code = subprocess.run(
        [sys.executable, str(SRC / "finetune_task1_validation_candidate_gpu.py")],
        cwd=ROOT,
        env=env,
    ).returncode

    metrics_path = REPORTS / f"task1_{suffix}_metrics.json"
    if code != 0 or not metrics_path.exists():
        return {
            "config": config,
            "output_suffix": suffix,
            "status": "failed",
            "return_code": code,
            "metrics_file": str(metrics_path),
        }

    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    metrics["status"] = "complete"
    metrics["beats_validation_target"] = metrics.get("validation_macro_f1", 0.0) > VALIDATION_TARGET
    return metrics


def main():
    REPORTS.mkdir(parents=True, exist_ok=True)
    results = [run_config(config) for config in selected_configs()]
    best = max(
        (item for item in results if item.get("status") == "complete"),
        key=lambda item: item.get("validation_macro_f1", 0.0),
        default=None,
    )
    payload = {
        "validation_target": VALIDATION_TARGET,
        "best_output_suffix": best.get("output_suffix") if best else "",
        "best_validation_macro_f1": best.get("validation_macro_f1") if best else 0.0,
        "results": results,
    }
    summary_path = REPORTS / "task1_text_mode_sweep_summary.json"
    summary_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print("\nWrote summary:", summary_path)
    if best:
        print("Best validation macro F1:", best.get("validation_macro_f1"))
        print("Best submission:", best.get("submission_file"))
        if best.get("validation_macro_f1", 0.0) <= VALIDATION_TARGET:
            print("Best did not beat the validation target. Keep the current seed-21 Kaggle best.")


if __name__ == "__main__":
    main()
