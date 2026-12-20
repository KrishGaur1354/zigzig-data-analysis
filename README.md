# Toxicity classification: does screening for harmful comments first help?

NTUST CSIE, Machine Learning (CS5087701), Fall 2026, final project.
Dataset: **Jigsaw Unintended Bias in Toxicity Classification** (Kaggle, 2019).

Project question: *does screening for harmful comments first improve toxicity labeling, and what happens to rare labels when the first stage misses a comment?*

The work is split into a two-stage pipeline plus a direct baseline:

| Person | Part | Method |
|---|---|---|
| 1 | Stage 1: harmful vs. harmless | word TF-IDF + logistic regression (NB baseline) |
| **2** | **Stage 2: which toxicity labels, within harmful comments** | **one-vs-rest LinearSVC, word + char TF-IDF** (this folder, `src/stage2_*.py`) |
| 3 (Bedo) | Direct 6-label baseline and pipeline evaluation | same SVM as Person 2, applied to every comment; optional DistilBERT |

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

### Ablation, baselines, data size

All rows use the same protocol (train on harmful-train, thresholds tuned on harmful-val, scored on harmful-test), macro-F1 over the six labels. Source: `outputs/stage2_ablation_baselines.csv`, `outputs/stage2_learning_curve.csv`.

**Feature sets and baselines**

| Model | Features | Macro-F1 | threat | sexual_explicit | obscene |
|---|---|---|---|---|---|
| **SVM, word + char (final)** | 403,323 | **0.754** | 0.607 | 0.635 | 0.696 |
| SVM, char only | 203,323 | 0.747 | 0.598 | 0.600 | 0.690 |
| SVM, word only | 200,000 (cap) | 0.746 | 0.592 | 0.629 | 0.678 |
| Multinomial NB, word | 200,000 | 0.658 | 0.508 | 0.467 | 0.502 |
| kNN (k=25, cosine, word) \* | 200,000 | 0.666 | 0.519 | 0.510 | 0.530 |
| SVM, word + char, same 5k subset \* | 403,323 | 0.767 | 0.664 | 0.641 | 0.704 |

\* kNN is slow, so it was scored on a fixed random 5,000-comment subset of harmful val/test. Compare it only with the last row, which is the SVM on the same subset (0.767 vs 0.666), not with the full-test rows.

- The SVM beats both baselines by about 9-10 macro-F1 points; the gap is largest on the rare labels (sexual_explicit 0.64 vs 0.47-0.51).
- Combining word and char features helps only modestly (+0.8 points over either alone). Char n-grams help `obscene` and `identity_attack` (spelling variants, obfuscation); word n-grams help `sexual_explicit`.

**Data size** (random subsets of the harmful training set, mean of 2 draws; 100% is one run)

| Training fraction | Comments | Macro-F1 | threat | sexual_explicit | identity_attack |
|---|---|---|---|---|---|
| 1% | ~1,000 | 0.581 | 0.369 | 0.288 | 0.602 |
| 5% | ~5,200 | 0.676 | 0.461 | 0.491 | 0.668 |
| 10% | ~10,400 | 0.708 | 0.530 | 0.553 | 0.680 |
| 25% | ~25,900 | 0.732 | 0.559 | 0.602 | 0.696 |
| 50% | ~51,800 | 0.743 | 0.585 | 0.616 | 0.703 |
| 100% | 103,677 | 0.754 | 0.607 | 0.635 | 0.717 |

- More data helps, with diminishing returns: 25% of the data reaches 97% of the full-data score (0.732 vs 0.754). The curve is still slowly rising at 100%.
- Rare labels benefit most (`sexual_explicit` 0.29 -> 0.64, `threat` 0.37 -> 0.61); `toxicity` and `insult` are flat after 1-5%.

**What the model learns** (top word weights, `outputs/stage2_top_features.txt`)

- `threat`: kill, shoot, die, hang, shot, death, burn. `sexual_explicit`: anatomical and sexual terms. These are clean lexical cues, so the remaining errors are probably context cases (quoting or discussing violence, rather than threatening it).
- `identity_attack` is dominated by **identity terms** (black, white, muslims, gay, jews...), not by abusive words. A linear model on words can therefore confuse a neutral mention of an identity group with an attack on it. This is the "unintended bias" issue the dataset is named for; we have not yet measured it (the dataset's identity columns would allow it).

## 6. Handoff to Person 3

`outputs/stage2_scores_val.csv.gz` and `stage2_scores_test.csv.gz` hold, for **every** val/test comment (including harmless ones), keyed by `id`: `harmful_gt`, `score_<label>` (raw SVM decision value) and `pred_<label>` (0/1 at the tuned threshold).

**Caution for the pipeline comparison:** the thresholds were tuned on harmful comments only, so they assume Stage 1 has already filtered. Run unfiltered, Stage 2 labels **99% of harmless test comments** with at least one label (mostly `toxicity` at 97% and `insult` at 59%). That is expected and is exactly why Stage 1 exists. If Stage 2 is chained behind Stage 1, re-check thresholds on the comments Stage 1 actually passes; the raw scores are saved so this needs no retraining.

## 7. Repository layout

```
src/common.py            data loading, label definition, shared split
src/stage2_svm.py        main Stage 2 run
src/stage2_analysis.py   ablation / learning curve / baselines / top features
src/flat_svm.py          Person 3 (Bedo): flat 6-label baseline
src/pipeline_eval.py     Person 3 (Bedo): Stage 1 -> Stage 2 chain vs flat baseline
outputs/                 metrics, thresholds, config, per-comment scores
outputs/prelim_jigsaw2018/   superseded 2018 preliminary run
data/                    raw data (git-ignored)
```

## 8. Person 3 (Bedo): flat baseline and pipeline evaluation

**Status:** code done and tested end to end on synthetic data in the 2019 format. Not yet run on the real data; the pipeline comparison also needs Person 1's output.

### Flat baseline (`src/flat_svm.py`)

- **Model:** the same featurizer and one-vs-rest LinearSVC as Stage 2 (imported from `stage2_svm.py`; C and class weight read from `outputs/stage2_config.json`), but applied to **every** comment with no Stage 1 screening. The only thing that differs from the pipeline is the two-stage design.
- **Training data:** all harmful train comments (103,677) plus a random sample of 2 harmless train comments per harmful one (`--neg-ratio`, seed 42), about 311k comments. All ~1.26 M train comments do not fit in laptop memory with 403k features. If memory is still tight, use `--neg-ratio 1`.
- **Thresholds:** one per label, the exact max-F1 threshold on **all** validation comments. `stage2_svm.best_threshold` searches the 1-99% score quantiles, which does not reach the right range here: threat is ~0.2% of all comments, so its best threshold lies above the 99th percentile.
- **Outputs:** `flat_scores_{val,test}.csv.gz` (same layout as `stage2_scores_*`), `flat_thresholds.json`, `flat_metrics_test.csv` (all test comments, plus `f1_on_harmful` for a direct comparison with Stage 2's table), `flat_config.json`.

### Pipeline evaluation (`src/pipeline_eval.py`)

Four systems, each scored on **all** 271k test comments (per-label precision / recall / F1, macro-F1):

| System | What it is |
|---|---|
| `flat` | flat baseline |
| `pipeline` | Stage 2 labels kept only where Stage 1 says harmful, Stage 2 thresholds as delivered |
| `pipeline_retuned` | same chain, Stage 2 thresholds re-tuned on the val comments Stage 1 passes (the caution in section 6) |
| `oracle_stage1` | Stage 2 behind a perfect Stage 1: upper bound of the two-stage design |

It also counts, per label, how many missed positives were screened out by Stage 1 and how many passed but were missed by Stage 2. Outputs: `pipeline_compare_test.csv`, `pipeline_miss_attribution.csv`, `pipeline_thresholds_retuned.json`, plus a LaTeX table printed for the report.

### Needed from Person 1

`outputs/stage1_scores_val.csv.gz` and `outputs/stage1_scores_test.csv.gz`, one row for **every** val/test comment in the shared split, keyed by `id`, with at least `pred_harmful` (0/1 at Person 1's tuned threshold). A `score_harmful` column (probability) is welcome for later analysis. If the column has another name, change `STAGE1_PRED` at the top of `pipeline_eval.py`.

### Run

```
cd src
python flat_svm.py        # flat baseline
python pipeline_eval.py   # after stage1_scores_* and stage2_scores_* exist
```
