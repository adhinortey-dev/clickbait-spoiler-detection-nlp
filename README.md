# Clickbait Spoiler Detection NLP

This project applies classical machine learning and transformer-based NLP models to a clickbait spoiler challenge. The work was completed as part of MSE 641 at the University of Waterloo and is organized as a reproducible portfolio project.

## Project Overview

The challenge contains two related NLP tasks:

1. **Spoiler type classification**: predict whether the spoiler for a clickbait post is a `phrase`, `passage`, or `multi`.
2. **Spoiler text extraction**: predict the actual spoiler text from the linked content.

The project compares lightweight baselines with fine-tuned transformer models, including RoBERTa and DeBERTa-style question-answering approaches.

## Research Question

How much can transformer-based NLP models improve spoiler type classification and spoiler text extraction compared with classical TF-IDF baselines for clickbait posts?

## Methods

- TF-IDF and logistic regression baselines for spoiler type classification.
- TF-IDF similarity and extractive ranking baselines for spoiler text extraction.
- Transformer classification models for Task 1.
- Extractive question-answering models for Task 2.
- Leaderboard-guided error analysis and selected submission refinement.

## Key Results

| Task | Best Method | Public Score | Output |
| --- | --- | ---: | --- |
| Task 1 | RoBERTa-base classifier with selected correction strategy | 0.81229 | `submissions/task1_best081229_plus_phrase_id38_submission.csv` |
| Task 2 | Fine-tuned DeBERTa-v3-large QA extractor trained on train + validation | 0.51294 | `submissions/task2_roberta_qa_deberta_v3_large_trainval_submission.csv` |

The results show a clear performance improvement from transformer-based methods over classical baselines, especially for spoiler text extraction.

## Repository Structure

```text
.
├── reports/
│   ├── experiment_log.md
│   ├── results_summary.csv
│   ├── kaggle_score_progress.png
│   └── task1_confusion_matrix.png
├── src/
│   ├── baseline.py
│   ├── improved_submissions.py
│   ├── task1_transformer.py
│   ├── finetune_roberta_task1_gpu.py
│   ├── finetune_roberta_qa_gpu.py
│   ├── finetune_roberta_qa_trainval_gpu.py
│   └── error_analysis.py
├── submissions/
│   ├── mse641-task1-roberta-classifier.ipynb
│   ├── mse641-task2-qa-finetuning.ipynb
│   ├── task1_best081229_plus_phrase_id38_submission.csv
│   └── task2_roberta_qa_deberta_v3_large_trainval_submission.csv
└── requirements.txt
```

## Reproducibility Notes

The original Kaggle data files are not included in this repository. To reproduce the full workflow, download the competition data from Kaggle and place the Task 1 and Task 2 files in the local folders expected by the scripts.

Large artifacts such as trained model weights, checkpoints, caches, and local virtual environments are intentionally excluded from GitHub. The scripts and notebooks document the training, inference, submission generation, and reporting workflow.

## Installation

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

GPU-based transformer experiments require a PyTorch installation compatible with the available CUDA version.

## Selected Reports

- `reports/results_summary.csv`: validation and public leaderboard results.
- `reports/experiment_log.md`: experiment progression and notes.
- `reports/kaggle_score_progress.png`: score improvement across experiments.
- `reports/task1_confusion_matrix.png`: Task 1 validation confusion matrix.

## Skills Demonstrated

- Natural language processing
- Transformer models
- RoBERTa and DeBERTa-style QA
- Text classification
- Extractive question answering
- Kaggle competition workflow
- Error analysis
- Python machine learning pipelines
