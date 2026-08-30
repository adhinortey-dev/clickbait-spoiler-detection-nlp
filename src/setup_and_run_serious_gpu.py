#!/usr/bin/env python3
"""Copy the bundle to Kaggle working space and optionally run old GPU candidates.

Run this from the uploaded Kaggle dataset, for example:

    python /kaggle/input/mse641-clickbait-experiment-bundle/src/setup_and_run_serious_gpu.py

The uploaded dataset is read-only, so this script copies it to
`/kaggle/working/project`. By default it does not start training; set
RUN_SERIOUS_EXPERIMENTS=1 only if you intentionally want the older candidates.
"""

import os
import shutil
import subprocess
import sys
from pathlib import Path


def source_root():
    return Path(__file__).resolve().parents[1]


def working_root():
    if Path("/kaggle/working").exists():
        return Path("/kaggle/working/project")
    return source_root()


def copy_tree(src, dst):
    if dst.exists():
        shutil.rmtree(dst)
    ignore = shutil.ignore_patterns("__pycache__", "*.pyc", ".ipynb_checkpoints")
    shutil.copytree(src, dst, ignore=ignore)


def run(project_root, name, script, env):
    full_env = os.environ.copy()
    full_env["PROJECT_ROOT"] = str(project_root)
    full_env.update(env)
    command = [sys.executable, str(project_root / "src" / script)]
    print("\n===", name, "===")
    print("Command:", " ".join(command))
    print("Environment overrides:", env)
    result = subprocess.run(command, cwd=project_root, env=full_env)
    if result.returncode != 0:
        print(f"FAILED: {name} returned {result.returncode}")
    return result.returncode


def seed_known_best_submissions(project_root):
    best_dir = project_root / "best_submissions"
    submissions_dir = project_root / "submissions"
    submissions_dir.mkdir(parents=True, exist_ok=True)
    if not best_dir.exists():
        return
    for path in best_dir.glob("*.csv"):
        target = submissions_dir / path.name
        shutil.copy2(path, target)
        print(f"Seeded known best submission: {target}")


def main():
    src = source_root()
    dst = working_root()
    if src != dst:
        print(f"Copying bundle from {src} to {dst}")
        copy_tree(src, dst)
    else:
        print(f"Using project root: {dst}")

    seed_known_best_submissions(dst)

    if os.environ.get("RUN_SERIOUS_EXPERIMENTS", "0") != "1":
        print("\nSetup complete. Project is ready at:")
        print(dst)
        print("\nNext Task 1 command:")
        print("%cd /kaggle/working/project")
        print("!python src/run_task1_text_mode_sweep_gpu.py")
        return

    failures = []

    task1_code = run(
        dst,
        "Task 1 DeBERTa-v3-base validation-selected classifier",
        "finetune_task1_validation_candidate_gpu.py",
        {
            "MODEL_NAME": "microsoft/deberta-v3-base",
            "OUTPUT_SUFFIX": "deberta_v3_base_val",
            "EPOCHS": "4",
            "LEARNING_RATE": "1.5e-5",
            "MAX_LENGTH": "320",
            "BATCH_SIZE": "8",
            "SEED": "41",
        },
    )
    if task1_code != 0:
        failures.append("Task 1 DeBERTa-v3-base")

    qa_data_code = run(dst, "Prepare Task 2 QA data", "prepare_qa_data.py", {})
    if qa_data_code != 0:
        failures.append("Prepare Task 2 QA data")
    else:
        task2_code = run(
            dst,
            "Task 2 DeBERTa-v3-large QA train+validation",
            "finetune_roberta_qa_trainval_gpu.py",
            {
                "MODEL_NAME": "deepset/deberta-v3-large-squad2",
                "OUTPUT_SUFFIX": "deberta_v3_large_trainval",
                "BATCH_SIZE": "2",
                "GRAD_ACCUM": "4",
                "EPOCHS": "2",
            },
        )
        if task2_code != 0:
            failures.append("Task 2 DeBERTa-v3-large QA")

    print("\nOutputs to download are in:")
    print(dst / "submissions")
    print("\nExpected files:")
    print(dst / "submissions" / "task1_deberta_v3_base_val_submission.csv")
    print(dst / "submissions" / "task2_roberta_qa_deberta_v3_large_trainval_submission.csv")
    print("\nTask 1 metrics, if generated:")
    print(dst / "reports" / "task1_deberta_v3_base_val_metrics.json")

    if failures:
        print("\nFailures:")
        for failure in failures:
            print("-", failure)
        print("If the Task 2 large model fails from memory, tell me and I will package a base-size fallback.")


if __name__ == "__main__":
    main()
