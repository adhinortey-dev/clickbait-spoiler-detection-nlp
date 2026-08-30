#!/usr/bin/env python3
"""Build Task 1 leaderboard candidates from saved probability files.

This script does not train. It reads `submissions/task1_*_probabilities.csv`
files, anchors on the current best public submission, and writes a small set of
controlled correction and ensemble CSVs.
"""

import csv
import json
from pathlib import Path

import numpy as np


def resolve_root():
    local_root = Path(__file__).resolve().parents[1]
    if (local_root / "task1" / "data").exists():
        return local_root
    return Path("/kaggle/working/project")


ROOT = resolve_root()
SUBMISSIONS = ROOT / "submissions"
REPORTS = ROOT / "reports"
BEST_DIR = ROOT / "best_submissions"
LABELS = ["multi", "passage", "phrase"]
ANCHOR_NAME = "task1_phrase_only_conf60_submission.csv"


def read_submission(path):
    with path.open(encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames
        rows = list(reader)
    return fieldnames, rows


def read_probs(path):
    ids = []
    probs = []
    predictions = []
    with path.open(encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            ids.append(str(row["id"]))
            probs.append([float(row[f"prob_{label}"]) for label in LABELS])
            predictions.append(row["prediction"])
    return ids, np.asarray(probs, dtype=float), predictions


def write_rows(path, fieldnames, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def load_anchor():
    for path in [SUBMISSIONS / ANCHOR_NAME, BEST_DIR / ANCHOR_NAME]:
        if path.exists():
            return path, *read_submission(path)
    raise FileNotFoundError(f"Could not find current best anchor {ANCHOR_NAME}")


def prediction_counts(rows, pred_col):
    counts = {label: 0 for label in LABELS}
    for row in rows:
        counts[row[pred_col]] = counts.get(row[pred_col], 0) + 1
    return counts


def build_threshold_candidates(anchor_fieldnames, anchor_rows, prob_path):
    id_col, pred_col = anchor_fieldnames[0], anchor_fieldnames[1]
    anchor_by_id = {str(row[id_col]): row[pred_col] for row in anchor_rows}
    ids, probs, predictions = read_probs(prob_path)
    rows_by_id = {str(row[id_col]): row for row in anchor_rows}
    stem = prob_path.stem.replace("_probabilities", "")
    outputs = []

    for threshold in [0.50, 0.55, 0.58, 0.60, 0.62, 0.65, 0.70]:
        new_rows = [dict(row) for row in anchor_rows]
        flips = []
        for row in new_rows:
            row_id = str(row[id_col])
            if row_id not in ids:
                continue
            index = ids.index(row_id)
            if probs[index, LABELS.index("phrase")] >= threshold and anchor_by_id[row_id] != "phrase":
                row[pred_col] = "phrase"
                flips.append(row_id)
        output = SUBMISSIONS / f"{stem}_anchor_conf60_phrase_thr{int(threshold * 100):02d}_submission.csv"
        write_rows(output, anchor_fieldnames, new_rows)
        outputs.append({
            "file": str(output),
            "type": "phrase_threshold",
            "probability_file": str(prob_path),
            "threshold": threshold,
            "num_flips": len(flips),
            "flipped_ids": flips,
            "prediction_counts": prediction_counts(new_rows, pred_col),
        })

    for label in LABELS:
        if label == "phrase":
            continue
        for threshold in [0.85, 0.90, 0.95]:
            new_rows = [dict(row) for row in anchor_rows]
            flips = []
            label_index = LABELS.index(label)
            for row in new_rows:
                row_id = str(row[id_col])
                if row_id not in ids:
                    continue
                index = ids.index(row_id)
                if probs[index, label_index] >= threshold and anchor_by_id[row_id] != label:
                    row[pred_col] = label
                    flips.append(row_id)
            output = SUBMISSIONS / f"{stem}_anchor_conf60_{label}_thr{int(threshold * 100):02d}_submission.csv"
            write_rows(output, anchor_fieldnames, new_rows)
            outputs.append({
                "file": str(output),
                "type": f"{label}_threshold",
                "probability_file": str(prob_path),
                "threshold": threshold,
                "num_flips": len(flips),
                "flipped_ids": flips,
                "prediction_counts": prediction_counts(new_rows, pred_col),
            })

    return outputs


def build_ensemble(anchor_fieldnames, anchor_rows, prob_paths):
    if len(prob_paths) < 2:
        return []
    id_col, pred_col = anchor_fieldnames[0], anchor_fieldnames[1]
    first_ids = None
    arrays = []
    used = []
    for path in prob_paths:
        ids, probs, _ = read_probs(path)
        if first_ids is None:
            first_ids = ids
        if ids == first_ids:
            arrays.append(probs)
            used.append(str(path))
    if len(arrays) < 2:
        return []

    mean_probs = np.mean(arrays, axis=0)
    pred_by_id = {
        row_id: LABELS[int(index)]
        for row_id, index in zip(first_ids, np.argmax(mean_probs, axis=1))
    }
    new_rows = []
    for row in anchor_rows:
        new_row = dict(row)
        new_row[pred_col] = pred_by_id.get(str(row[id_col]), new_row[pred_col])
        new_rows.append(new_row)
    output = SUBMISSIONS / "task1_probability_mean_ensemble_submission.csv"
    write_rows(output, anchor_fieldnames, new_rows)
    return [{
        "file": str(output),
        "type": "probability_mean_ensemble",
        "probability_files": used,
        "prediction_counts": prediction_counts(new_rows, pred_col),
    }]


def main():
    SUBMISSIONS.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(parents=True, exist_ok=True)
    anchor_path, fieldnames, anchor_rows = load_anchor()
    probability_paths = sorted(SUBMISSIONS.glob("task1_*_probabilities.csv"))

    outputs = [{
        "file": str(anchor_path),
        "type": "current_best_anchor",
        "public_score": 0.78985,
        "prediction_counts": prediction_counts(anchor_rows, fieldnames[1]),
    }]
    for prob_path in probability_paths:
        outputs.extend(build_threshold_candidates(fieldnames, anchor_rows, prob_path))
    outputs.extend(build_ensemble(fieldnames, anchor_rows, probability_paths))

    manifest = REPORTS / "task1_probability_candidate_manifest.json"
    manifest.write_text(json.dumps(outputs, indent=2), encoding="utf-8")
    print("Wrote:", manifest)
    for item in outputs:
        print(Path(item["file"]).name, item["type"], item.get("num_flips", ""))


if __name__ == "__main__":
    main()
