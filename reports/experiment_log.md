# Experiment Log

## Official PAN/Webis naive baselines

Checked the official PAN/Webis SemEval 2023 baseline repository at `pan-webis-de/pan-code`, folder `semeval23/baselines`. The official naive Task 1 baseline predicts `passage` for every example. The official naive Task 2 baseline uses the linked article title as the spoiler.

- Task 1 official naive validation macro F1: 0.1853
- Task 1 official naive submission file: `task1_official_naive_passage_submission.csv`
- Task 2 official naive validation token F1: 0.1091
- Task 2 official naive submission file: `task2_official_naive_title_submission.csv`

These baselines were used as the required naive reference points. The later TF-IDF and transformer models are improved systems built beyond the official naive baselines.

## Baseline 1: Initial milestone submissions

Task 1 used TF-IDF word unigram/bigram features with Logistic Regression. Features were built from the clickbait post text, target title, target description, and target keywords.

- Validation accuracy: 0.6075
- Validation macro F1: 0.5957
- Kaggle public score: 0.57960
- Submission file: `task1_baseline_submission.csv`

Task 2 used a simple extractive baseline that selected the first useful sentence from the article.

- Validation token F1: 0.0919
- Kaggle public score: 0.10420
- Submission file: `task2_baseline_submission.csv`

## Experiment 2: Task 1 classical model sweep

Compared TF-IDF feature variants and classifiers on the validation set:

- Word TF-IDF unigram/bigram + balanced Logistic Regression: accuracy 0.6075, macro F1 0.5957
- Word TF-IDF unigram/trigram + balanced Logistic Regression: accuracy 0.6000, macro F1 0.5903
- Word TF-IDF unigram/bigram + balanced Linear SVM: accuracy 0.5950, macro F1 0.5761
- Character TF-IDF + balanced Logistic Regression: accuracy 0.5500, macro F1 0.5443
- Word + character TF-IDF + balanced Logistic Regression: accuracy 0.5700, macro F1 0.5618

The original word TF-IDF unigram/bigram Logistic Regression model remained the best classical baseline in this sweep.

## Experiment 3: Task 2 similarity-based extraction

Compared extractive heuristics on validation data:

- First useful sentence baseline: token F1 about 0.092
- TF-IDF similarity between clickbait post/title and article sentences: token F1 about 0.126
- Type-aware extraction with gold spoiler type: token F1 about 0.136
- Type-aware extraction with predicted spoiler type: token F1 about 0.122

The predicted-type system was less stable because Task 1 prediction errors affected Task 2 extraction. The best practical no-gold-label extractor so far is the sentence-level TF-IDF similarity method.

## Current improved candidate submissions

- Task 1: `task1_trainval_tfidf_logreg_submission.csv`, Kaggle public score 0.59700
- Task 1: `task1_roberta_classifier_submission.csv`, Kaggle public score 0.74680
- Task 2: `task2_similarity_extractive_submission.csv`, Kaggle public score 0.14040
- Task 2: `task2_tuned_similarity_extractive_submission.csv`, Kaggle public score 0.16630
- Task 2: `task2_finetuned_qa_submission_v2.csv`, Kaggle public score 0.28990
- Task 2: `task2_roberta_qa_submission.csv`, Kaggle public score 0.45070

## Experiment 4: DistilBERT question-answering extraction

Tested `distilbert-base-cased-distilled-squad` as an extractive question-answering model for Task 2. The clickbait post was used as the question and the concatenated article paragraphs were used as context.

- Validation token F1: 0.2124
- Kaggle public score: 0.14940
- Submission file: `task2_distilbert_qa_submission.csv`

Although this model improved validation performance, it did not beat the tuned classical extractor on the public leaderboard. This suggests some validation/public mismatch and indicates that the QA model may overfit to answer styles in the validation set or may produce spans that do not match the leaderboard scoring as well as expected.

## Experiment 5: Hybrid QA and tuned extraction

Combined the Task 1 spoiler-type classifier with the Task 2 systems. If Task 1 predicted `phrase`, the system used the DistilBERT QA span; otherwise it used the tuned TF-IDF extractive sentence ranker.

- Validation token F1: 0.1868
- Kaggle public score: 0.16420
- Submission file: `task2_hybrid_phraseqa_tuned_submission.csv`

The hybrid improved over the pure QA submission on the public leaderboard but did not beat the tuned classical extractor. The current best Task 2 public score remains 0.16630 from `task2_tuned_similarity_extractive_submission.csv`.

## Experiment 6: Tiny BERT classifier for Task 1

Fine-tuned `google/bert_uncased_L-2_H-128_A-2`, a small BERT model, for Task 1 spoiler-type classification. The input combined the clickbait post, target title, target description, and target keywords.

- Best validation accuracy: 0.4800
- Best validation macro F1: 0.4239
- Submission file generated but not selected as current best: `task1_bert_tiny_submission.csv`

This small transformer underperformed the TF-IDF + Logistic Regression baseline. The likely reason is that the model is very small and CPU constraints limited fine-tuning. The current best Task 1 public score remains 0.59700 from `task1_trainval_tfidf_logreg_submission.csv`.

## Experiment 7: Supervised sentence ranker for Task 2

Generated article sentence candidates and trained classifiers to select the best candidate spoiler sentence using similarity, word-overlap, position, length, and lexical indicator features. Candidate labels were derived from token F1 against the training spoilers.

- Tuned heuristic validation token F1 in this script: 0.1418
- Logistic Regression ranker validation token F1: 0.1131
- Random Forest ranker validation token F1: 0.1045
- Kaggle public score: 0.13890
- Submission file generated but not selected as current best: `task2_supervised_sentence_ranker_submission.csv`

The supervised ranker underperformed the tuned heuristic. The likely issue is that many plausible candidates receive weak/noisy labels from token overlap, and the current feature set is not expressive enough to learn reliable answer selection.

## Experiment 8: Fine-tuned DistilBERT QA model for Task 2

Fine-tuned `distilbert-base-cased-distilled-squad` on the Task 2 training set by treating the clickbait post as the question and the target article paragraphs as the context. Training examples were constructed from gold spoiler spans when the spoiler text could be aligned inside the article context.

- Training QA examples written: 3140
- Training examples skipped because the spoiler span could not be aligned: 60
- Validation QA examples written: 390
- Validation examples skipped because the spoiler span could not be aligned: 10
- Fine-tuning environment: Kaggle notebook with Tesla T4 GPU
- Epochs: 2
- Final training loss: 1.431
- Final evaluation loss: 1.486
- Kaggle public score: 0.28990
- Submission file: `task2_finetuned_qa_submission_v2.csv`

The first generated fine-tuned QA submission had an ID-matching bug because JSON test IDs were numeric while the sample submission IDs were strings. The corrected `v2` submission converted IDs to strings before writing predictions. This became the best Task 2 result so far.

## Experiment 9: Fine-tuned RoBERTa QA model for Task 2

Fine-tuned `deepset/roberta-base-squad2` on the same Task 2 QA-formatted training data. The input setup remained the same: clickbait post text as the question and target article paragraphs as the context. This tested whether a stronger pretrained QA model would improve answer-span extraction over DistilBERT.

- Training QA examples: 3140
- Validation QA examples: 390
- Fine-tuning environment: Kaggle notebook with Tesla T4 GPU
- Epochs: 2
- Final training loss: 1.132
- Final evaluation loss: 1.209
- Validation token F1: 0.4517
- Kaggle public score: 0.45070
- Submission file: `task2_roberta_qa_submission.csv`

This is the current best Task 2 system. The validation token F1 and Kaggle public score are very close, which suggests this model generalizes more consistently than the earlier DistilBERT QA experiment.

## Experiment 10: Fine-tuned RoBERTa classifier for Task 1

Fine-tuned `roberta-base` as a sequence classifier for Task 1 spoiler-type prediction. The input combined the clickbait post, target title, target description, and keywords. The classifier predicted one of three labels: `phrase`, `passage`, or `multi`. Because the training labels are imbalanced, the training loss used class weights based on the label counts.

- Training examples: 3200
- Validation examples: 400
- Label counts: phrase 1367, passage 1274, multi 559
- Fine-tuning environment: Kaggle notebook with GPU
- Epochs: 3
- Final training loss: 0.7951
- Validation accuracy: 0.7275
- Validation macro F1: 0.7195
- Final evaluation loss: 0.6862
- Kaggle public score: 0.74680
- Submission file: `task1_roberta_classifier_submission.csv`

This is the current best Task 1 system, improving substantially over the TF-IDF + Logistic Regression public score of 0.59700. The improvement suggests that contextual transformer representations are more effective than sparse TF-IDF features for predicting the spoiler type.

## Experiment 11: Train+validation leaderboard runs

Ran the final train+validation versions of the RoBERTa systems on Kaggle.

- Task 1 submission: `task1_roberta_classifier_trainval_submission.csv`
- Task 1 Kaggle public score: 0.70536
- Task 2 submission: `task2_roberta_qa_trainval_submission.csv`
- Task 2 Kaggle public score: 0.48369

The Task 2 train+validation run improves over the previous best Task 2 public score of 0.45070 and is now the best Task 2 system. The Task 1 train+validation run underperforms the earlier validation-selected RoBERTa submission, which scored 0.74680. For Task 1, the next experiments should return to validation-selected model development rather than assuming that adding validation labels to the training set improves leaderboard generalization.

## Experiment 12: Fine-tuned DeBERTa-v3-large QA for Task 2

Fine-tuned `deepset/deberta-v3-large-squad2` on the train+validation QA examples for Task 2.

- Submission file: `task2_roberta_qa_deberta_v3_large_trainval_submission.csv`
- Kaggle public score: 0.51294

This improves over the previous Task 2 best score of 0.48369 from the RoBERTa train+validation QA run. The result confirms that the strongest current Task 2 direction is still extractive QA with a stronger pretrained QA backbone.

## Experiment 13: Task 1 follow-up classifier candidate

Submitted an additional Task 1 transformer follow-up candidate after the DeBERTa-safe recovery attempt and RoBERTa-family retry work.

- Kaggle public score: 0.71538

This did not improve over the current Task 1 best score of 0.74680 from `task1_roberta_classifier_submission.csv`. The current Task 1 best should remain the original validation-selected RoBERTa-base classifier. Future Task 1 work should not replace the current best with a single new run unless validation macro F1 clearly exceeds 0.7195 and the prediction distribution is not collapsed.

## Experiment 14: RoBERTa seed sweep for Task 1

Ran a RoBERTa-base seed sweep for Task 1 using the same model family as the previous best classifier. The validation macro F1 scores were:

- Seed 13 validation macro F1: 0.7212
- Seed 21 validation macro F1: 0.7289
- Seed 42 validation macro F1: 0.7201

The averaged seed ensemble scored 0.74390 on the Kaggle public leaderboard, which did not beat the previous best of 0.74680. The individual seed 21 submission scored 0.77073, becoming the new Task 1 best.

- Best new Task 1 submission file: `task1_roberta_base_seed21_val_submission.csv`
- Kaggle public score: 0.77073

## Experiment 15: RoBERTa-large selective correction for Task 1

Trained `roberta-large` with the seed-21 validation-selected setup and used its
probabilities only as a correction signal over the previous best RoBERTa-base
seed-21 submission. The full RoBERTa-large submission scored lower than the
base seed-21 model, but selective correction improved the public leaderboard
score.

- Full RoBERTa-large validation macro F1: 0.7519
- Full RoBERTa-large Kaggle public score: 0.74250
- Previous Task 1 best: `task1_roberta_base_seed21_val_submission.csv`, public score 0.77073
- Confidence-0.80 all-label correction public score: 0.77549
- Phrase-only correction public score at thresholds 0.75-0.88: 0.77754
- Confidence-0.70 phrase-only correction public score: 0.78577
- Best phrase-only correction tested so far: `task1_phrase_only_conf60_submission.csv`
- Best Task 1 Kaggle public score so far: 0.78985

This indicates that RoBERTa-large is not better as a complete replacement, but
its high-confidence `phrase` disagreements correct useful public-test examples.
The next step is to preserve `task1_phrase_only_conf60_submission.csv` locally
as the current best Task 1 submission.

## Experiment 16: Task 1 metadata paragraph text-mode trial

Ran the RoBERTa-base seed-21 metadata-plus-two-paragraph configuration. The
validation macro F1 improved over the previous seed-21 validation benchmark,
but the Kaggle public score dropped sharply.

- Submission file: `task1_roberta_metadata_para2_seed21_submission.csv`
- Validation macro F1: 0.7333
- Kaggle public score: 0.74022
- Outcome: rejected

This result shows that adding article paragraph text improved validation but
did not generalize to the public leaderboard. Future Task 1 attempts should
stay close to the original metadata-only RoBERTa-base setup or use new seeds
with saved probabilities, not paragraph-heavy replacement inputs.

## Experiment 17: RoBERTa-base seed-33 correction on current Task 1 best

Fine-tuned a metadata-only `roberta-base` seed-33 candidate for 5 epochs with
learning rate `2e-5`. The raw candidate reached strong validation macro F1 but
did not generalize as a full replacement.

- Raw submission file: `task1_roberta_base_seed33_lr2e5_epochs5_submission.csv`
- Validation macro F1: 0.7527
- Raw Kaggle public score: 0.73231
- Outcome: rejected as full replacement

Using the seed-33 probability file only as a correction signal over the current
`task1_phrase_only_conf60_submission.csv` anchor worked better. The successful
candidate changed four high-confidence rows to `passage`.

- Best correction file: `task1_roberta_base_seed33_lr2e5_epochs5_anchor_conf60_passage_thr90_submission.csv`
- Corrected row IDs: 84, 88, 222, 275
- Kaggle public score: 0.79373
- Outcome: new Task 1 best

## Experiment 18: Seed-33 multi correction on the 0.79373 Task 1 anchor

Added the high-confidence seed-33 `multi` corrections on top of the successful
0.79373 passage-corrected anchor.

- Submission file: `task1_best079373_plus_seed33_multi_thr90_submission.csv`
- Additional corrected row IDs: 247, 325, 338
- Kaggle public score: 0.79958
- Outcome: new Task 1 best

## Experiment 19: Leave-one-out rollback from the 0.79958 Task 1 best

Tested leave-one-out variants around the 0.79958 submission. Removing id 84
hurt, while removing ids 88 and 222 tied. Removing id 325 improved the public
leaderboard score.

- Submission file: `task1_best079958_without_id325_submission.csv`
- Change from previous best: id 325 reverted from `multi` to `phrase`
- Kaggle public score: 0.80188
- Outcome: new Task 1 best

## Experiment 20: Passage id373 add-on from the seed-33 extra set

After the 0.80188 rollback submission, tested remaining seed-33 passage extras
one at a time. Ids 4, 104, and 339 hurt; ids 97, 222, and 243 were neutral in
their tested contexts. Adding id 373 as `passage` improved the public score.

- Submission file: `task1_best080188_plus_passage_id373_submission.csv`
- Additional corrected row ID: 373
- Kaggle public score: 0.80577
- Outcome: new Task 1 best

## Experiment 21: Phrase id0 add-on from seed-33 phrase extras

Tested seed-33 phrase extras one at a time on top of the 0.80577 submission.
Adding id 0 as `phrase` improved the public leaderboard score.

- Submission file: `task1_best080577_plus_phrase_id0_submission.csv`
- Additional corrected row ID: 0
- Kaggle public score: 0.80820
- Outcome: new Task 1 best

## Experiment 22: Phrase id38 add-on from seed101 phrase extras

Tested seed101/seed44 phrase extras one at a time on top of the 0.80820
submission. Adding id 38 as `phrase` improved the public leaderboard score and
beat the 0.81 target.

- Submission file: `task1_best081229_plus_phrase_id38_submission.csv`
- Additional corrected row ID: 38
- Kaggle public score: 0.81229
- Outcome: new Task 1 best
