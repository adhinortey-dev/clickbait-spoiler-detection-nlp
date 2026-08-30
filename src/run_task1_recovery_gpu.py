#!/usr/bin/env python3
"""Run practical Task 1 recovery candidates after a failed large run."""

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
SRC_DIR = ROOT / "src"


def run(name, overrides):
    env = os.environ.copy()
    env["PROJECT_ROOT"] = str(ROOT)
    env.update(overrides)
    command = [sys.executable, str(SRC_DIR / "finetune_task1_validation_candidate_gpu.py")]
    print("\n===", name, "===")
    print("Overrides:", overrides)
    return subprocess.run(command, cwd=ROOT, env=env).returncode


def main():
    candidates = [
        (
            "Task 1 DeBERTa-v3-base memory-safe",
            {
                "MODEL_NAME": "microsoft/deberta-v3-base",
                "OUTPUT_SUFFIX": "deberta_v3_base_safe",
                "EPOCHS": "3",
                "LEARNING_RATE": "1.5e-5",
                "MAX_LENGTH": "256",
                "BATCH_SIZE": "4",
                "GRAD_ACCUM": "2",
                "SEED": "41",
            },
        ),
        (
            "Task 1 RoBERTa-base seed retry",
            {
                "MODEL_NAME": "roberta-base",
                "OUTPUT_SUFFIX": "roberta_base_seed7_val",
                "EPOCHS": "4",
                "LEARNING_RATE": "2e-5",
                "MAX_LENGTH": "256",
                "BATCH_SIZE": "8",
                "SEED": "7",
            },
        ),
    ]

    for name, overrides in candidates:
        code = run(name, overrides)
        if code != 0:
            print(f"FAILED: {name} returned {code}")

    print("\nCheck:")
    print(ROOT / "submissions")
    print(ROOT / "reports")
    print("\nSubmit a Task 1 candidate only if its metrics JSON shows validation_macro_f1 > 0.7195.")


if __name__ == "__main__":
    main()
