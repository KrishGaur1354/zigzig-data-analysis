# Toxicity classification: does screening for harmful comments first help?

NTUST CSIE, Machine Learning (CS5087701), Fall 2026, final project.
Dataset: **Jigsaw Unintended Bias in Toxicity Classification** (Kaggle, 2019).

Project question: *does screening for harmful comments first improve toxicity labeling, and what happens to rare labels when the first stage misses a comment?*

The work is split into a two-stage pipeline plus a direct baseline:

| Person | Part | Method |
|---|---|---|
| 1 | Stage 1: harmful vs. harmless | word TF-IDF + logistic regression (NB baseline) |
| **2** | **Stage 2: which toxicity labels, within harmful comments** | **one-vs-rest LinearSVC, word + char TF-IDF** (this folder, `src/stage2_*.py`) |
| 3 | Direct 6-label baseline and pipeline evaluation | same SVM as Person 2, applied to every comment; optional DistilBERT |

---

## 1. Data we have obtained

Everything below was downloaded into `data/` (git-ignored, ~400 MB). Nothing was scraped; both come from public Hugging Face mirrors of the Kaggle files because Kaggle needs an account and rule acceptance.

| # | Dataset | Source | Files / size | Rows | Status |
|---|---|---|---|---|---|
| 1 | **Jigsaw Unintended Bias in Toxicity Classification (2019)**, Kaggle competition `train.csv` | [`shuttie/jigsaw-unintended-bias`](https://huggingface.co/datasets/shuttie/jigsaw-unintended-bias) on Hugging Face, file `data/train.csv.gz` | `data/jigsaw2019/train.csv.gz`, 286 MB gzipped | 1,804,874 comments, 45 columns (3 have no text, dropped) | **Used. This is the project dataset.** |
| 2 | Jigsaw **Toxic Comment Classification Challenge (2018)**, `train.csv` | [`thesofakillers/jigsaw-toxic-comment-classification-challenge`](https://huggingface.co/datasets/thesofakillers/jigsaw-toxic-comment-classification-challenge) | `data/jigsaw2018/train.csv`, 69 MB | 159,571 comments, 6 binary labels (`toxic, severe_toxic, obscene, threat, insult, identity_hate`) | Superseded. Used only for a first preliminary Stage 2 run (macro-F1 0.699 on harmful test comments); results kept in `outputs/prelim_jigsaw2018/` for reference, not used in the report. |
| 3 | Jigsaw 2018 `test.csv` | same mirror as #2 | `data/jigsaw2018/test.csv`, 60 MB | 153,164 comments, no labels | Downloaded, unused. |
| 4 | Jigsaw 2018 `test_labels.csv` | same mirror as #2 | `data/jigsaw2018/test_labels.csv`, 5 MB | 153,164 rows; 63,978 labeled, the rest are `-1` (not scored) | Downloaded, unused. |

Not downloaded: the 2019 competition's test files (`test.csv`, `test_public_expanded`, `test_private_expanded`). We split `train.csv` ourselves instead (section 3).

### Why the label set is not exactly the plan's

The 2019 data does not have the 2018 binary labels. Each of its label columns is the **fraction of annotators** who flagged the comment (0 to 1). We binarize at **≥ 0.5**, which is the competition's own rule for the `target` column.

Counts at ≥ 0.5 among the 1,804,874 comments:

| Raw column | Positives | Used as label |
|---|---|---|
| `target` | 144,334 | `toxicity` |
| `insult` | 106,534 | `insult` |
| `identity_attack` | 13,410 | `identity_attack` (2018's `identity_hate`) |
| `obscene` | 9,603 | `obscene` |
| `sexual_explicit` | 4,686 | `sexual_explicit` |
| `threat` | 4,280 | `threat` |
| `severe_toxicity` | **13** | **dropped**: too few positives to train or evaluate |

So the six labels are `toxicity, obscene, identity_attack, insult, threat, sexual_explicit`. A comment is **harmful** if any of the six is positive: **148,547 comments (8.2%)**. 4,213 of those are harmful only through a sub-label while `target` < 0.5.

The label set is defined in one place, `src/common.py` (`RAW`, `LABELS`, `THRESH`). All three people must use the same definition.

## 2. Setup

```
pip install numpy pandas scipy scikit-learn
# put train.csv.gz at data/jigsaw2019/train.csv.gz
cd src
python stage2_svm.py          # main Stage 2 run (~26 min on a laptop CPU)
python stage2_analysis.py     # ablation, learning curve, baselines (~25 min)
```

## 3. Shared split (agree on this before comparing results)

`src/common.py` assigns each comment to train / val / test (70 / 15 / 15) from `md5(id) % 100`. It depends only on the comment `id`, so everyone gets the identical partition without sharing files.

| Split | All comments | Harmful |
|---|---|---|
| train | ~1.26 M | 103,677 |
| val | 271,515 | 22,445 |
| test | 271,208 | 22,425 |

## 4. Stage 2 method (Person 2)

- **Training data:** train-split comments that are ground-truth harmful (103,677).
- **Features:** word TF-IDF (1-2 grams, min_df 2, ≤200k) + char_wb TF-IDF (2-5 grams, min_df 3, ≤300k), sublinear TF; **403,323 features** after filtering. Exact settings are in `outputs/stage2_config.json`; Person 3 should reuse them.
- **Model:** six independent `LinearSVC`s (one-vs-rest, since a comment can have several labels).
- **Tuning:** C ∈ {0.01, 0.03, 0.1, 0.3} × class weight ∈ {none, balanced}, chosen by validation macro-F1 → **C = 0.3, no class weighting**. C = 0.3 is the largest value tried, so slightly larger C might help a little.
- **Thresholds:** one per label, picked to maximize F1 on harmful validation comments (`outputs/stage2_thresholds.json`).
- **Metric:** per-label F1 (plus precision, recall, average precision) on the ground-truth harmful **test** comments, with 95% bootstrap CIs (1,000 resamples). F1 rather than accuracy, because the labels are rare and accuracy would reward predicting all zeros.

## 5. Stage 2 results

Ground-truth harmful test comments (22,425). Source: `outputs/stage2_metrics_test.csv`.

| Label | Support | Precision | Recall | F1 | F1 95% CI |
|---|---|---|---|---|---|
| toxicity | 21,787 | 0.973 | 0.991 | **0.982** | 0.980-0.983 |
| insult | 16,028 | 0.847 | 0.934 | **0.888** | 0.885-0.892 |
| identity_attack | 2,004 | 0.652 | 0.795 | **0.717** | 0.701-0.731 |
| obscene | 1,419 | 0.628 | 0.781 | **0.696** | 0.678-0.714 |
| sexual_explicit | 687 | 0.588 | 0.690 | **0.635** | 0.605-0.663 |
| threat | 663 | 0.598 | 0.617 | **0.607** | 0.574-0.636 |
| **Macro** | | 0.714 | 0.801 | **0.754** | 0.737-0.770 |

- **Hardest labels: threat, then sexual_explicit and obscene.** Threat and sexual_explicit are each only ~3% of harmful comments.
- `toxicity` is positive for 97% of harmful comments, so its high F1 mostly reflects the base rate. The macro average is the number to compare across models.
- Per-label thresholds matter: macro-F1 is 0.754 with tuned thresholds and 0.698 at the default threshold 0. Threat drops from 0.607 to 0.470.
- Model size: 403,323 features × 6 SVMs = 2.42 M weights (2.13 M non-zero).

### Ablation, learning curve, baselines

*In progress: `src/stage2_analysis.py` is still running; tables will be added in the next commit.*

## 6. Handoff to Person 3

`outputs/stage2_scores_val.csv.gz` and `stage2_scores_test.csv.gz` hold, for **every** val/test comment (including harmless ones), keyed by `id`: `harmful_gt`, `score_<label>` (raw SVM decision value) and `pred_<label>` (0/1 at the tuned threshold).

**Caution for the pipeline comparison:** the thresholds were tuned on harmful comments only, so they assume Stage 1 has already filtered. Run unfiltered, Stage 2 labels **99% of harmless test comments** with at least one label (mostly `toxicity` at 97% and `insult` at 59%). That is expected and is exactly why Stage 1 exists. If Stage 2 is chained behind Stage 1, re-check thresholds on the comments Stage 1 actually passes; the raw scores are saved so this needs no retraining.

## 7. Repository layout

```
src/common.py            data loading, label definition, shared split
src/stage2_svm.py        main Stage 2 run
src/stage2_analysis.py   ablation / learning curve / baselines / top features
outputs/                 metrics, thresholds, config, per-comment scores
outputs/prelim_jigsaw2018/   superseded 2018 preliminary run
data/                    raw data (git-ignored)
```
