#!/usr/bin/env python3
"""Stage a compact local/Kaggle bundle containing code and competition data."""

import argparse
import shutil
import zipfile
from pathlib import Path


IGNORE_NAMES = {
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ipynb_checkpoints",
}

IGNORE_SUFFIXES = {
    ".pyc",
    ".pyo",
}


def copy_tree(source, destination):
    if not source.exists():
        raise FileNotFoundError(f"Missing required directory: {source}")
    if destination.exists():
        shutil.rmtree(destination)
    shutil.copytree(
        source,
        destination,
        ignore=lambda _directory, names: [
            name
            for name in names
            if name in IGNORE_NAMES or Path(name).suffix in IGNORE_SUFFIXES
        ],
    )


def write_zip(source_root, zip_path):
    if zip_path.exists():
        zip_path.unlink()
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(source_root.rglob("*")):
            if path.is_dir():
                continue
            relative_name = path.relative_to(source_root).as_posix()
            archive.write(path, relative_name)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-root", required=True, type=Path)
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument("--zip-path", type=Path)
    args = parser.parse_args()

    source_root = args.source_root.resolve()
    output_root = args.output_root.resolve()
    output_root.mkdir(parents=True, exist_ok=True)

    copy_tree(source_root / "task1" / "data", output_root / "task1" / "data")
    copy_tree(source_root / "task2" / "data", output_root / "task2" / "data")
    copy_tree(Path(__file__).resolve().parent, output_root / "src")
    readme = Path(__file__).resolve().parents[1] / "SERIOUS_GPU_README.md"
    if readme.exists():
        shutil.copy2(readme, output_root / "SERIOUS_GPU_README.md")

    print(f"Staged experiment bundle: {output_root}")
    print("Run from the bundle root:")
    print("  python src/setup_and_run_serious_gpu.py")
    print("  python src/run_kaggle_candidate_queue.py")
    print("  python src/finetune_task1_validation_candidate_gpu.py")
    print("  python src/finetune_roberta_task1_trainval_gpu.py")
    print("  python src/prepare_qa_data.py")
    print("  python src/finetune_roberta_qa_trainval_gpu.py")
    print("  python src/finetune_bart_task2_gpu.py")

    if args.zip_path:
        zip_path = args.zip_path.resolve()
        write_zip(output_root, zip_path)
        print(f"Wrote Kaggle-compatible zip: {zip_path}")


if __name__ == "__main__":
    main()
