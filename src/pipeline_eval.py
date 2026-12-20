"""Person 3 / Pipeline evaluation: chain Stage 1 -> Stage 2 and compare with the flat baseline on ALL test comments.

Inputs (outputs/), all keyed by `id`:
  stage1_scores_{val,test}.csv.gz  Person 1: at least `id` and `pred_harmful` (0/1)
  stage2_scores_{val,test}.csv.gz  Person 2 (stage2_svm.py)
  flat_scores_{val,test}.csv.gz    Person 3 (flat_svm.py)
Ground-truth labels come from common.load(), so data/jigsaw2019/train.csv.gz must be present.

Systems compared, each scored on every test comment (per-label precision / recall / F1, macro-F1):
  flat              flat baseline (flat_svm.py)
  pipeline          Stage 2 predictions kept only where Stage 1 says harmful; Stage 2 thresholds as delivered
  pipeline_retuned  same chain, but each Stage 2 threshold re-tuned on the val comments Stage 1 passes
                    (Person 2's caution in README section 6: the delivered thresholds assume a perfect filter)
  oracle_stage1     Stage 2 behind a perfect Stage 1 (ground-truth harmful): upper bound of the two-stage design

Miss attribution: for each label, the test positives a pipeline misses, split into
  stage1 = the comment was screened out by Stage 1, stage2 = it passed but Stage 2 did not predict the label.

Outputs (outputs/):
  pipeline_compare_test.csv        per-label P/R/F1 for the four systems, plus a MACRO row
  pipeline_miss_attribution.csv    miss counts per label
  pipeline_thresholds_retuned.json the re-tuned Stage 2 thresholds
and a LaTeX table of F1 / recall printed for the report.

Usage:  cd src && python pipeline_eval.py
"""
import json

import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_fscore_support

from common import LABELS, OUT, load
from flat_svm import best_threshold_exact

STAGE1_PRED = "pred_harmful"  # Person 1's 0/1 column; change here if their file uses another name
SYSTEMS = ["flat", "pipeline", "pipeline_retuned", "oracle_stage1"]


def read(prefix, split):
    path = OUT / f"{prefix}_scores_{split}.csv.gz"
    if not path.exists():
        raise SystemExit(f"missing {path.name}: run the script that produces it first")
    d = pd.read_csv(path)
    d["id"] = d["id"].astype(str)
    return d


def joined(split, truth):
    """Ground truth + Stage 1 + Stage 2 + flat for one split, one row per comment, in the same order."""
    s1 = read("stage1", split)
    if STAGE1_PRED not in s1.columns:
        raise SystemExit(f"stage1_scores_{split}.csv.gz has no `{STAGE1_PRED}` column; set STAGE1_PRED")
    s2 = read("stage2", split).drop(columns=["split", "harmful_gt"])
    fl = read("flat", split).drop(columns=["split", "harmful_gt"])
    d = (truth[truth.split == split][["id", "harmful", *LABELS]]
         .merge(s1[["id", STAGE1_PRED]], on="id", validate="one_to_one")
         .merge(s2.add_prefix("s2_").rename(columns={"s2_id": "id"}), on="id", validate="one_to_one")
         .merge(fl.add_prefix("flat_").rename(columns={"flat_id": "id"}), on="id", validate="one_to_one"))
    n_truth = int((truth.split == split).sum())
    assert len(d) == n_truth, f"{split}: {len(d)} rows after joining, expected {n_truth}; check that every file covers every comment"
    return d


def cols(prefix, kind):
    return [f"{prefix}{kind}_{lab}" for lab in LABELS]


def retune_stage2(va):
    """Per label: threshold on Stage 2 scores that maximises pipeline F1 on val (screened-out positives count as misses)."""
    passed = va[STAGE1_PRED].values == 1
    thr = {}
    for lab in LABELS:
        y = va[lab].values
        thr[lab] = best_threshold_exact(y[passed], va[f"s2_score_{lab}"].values[passed],
                                        extra_fn=int(y[~passed].sum()))
    return thr


def main():
    truth = load()
    va, te = joined("val", truth), joined("test", truth)
    thr = retune_stage2(va)
    json.dump(thr, open(OUT / "pipeline_thresholds_retuned.json", "w"), indent=2)

    Y = te[LABELS].values
    h1 = te[STAGE1_PRED].values[:, None]                      # Stage 1 decision, (n, 1) so it broadcasts over labels
    s2_scores = te[cols("s2_", "score")].values
    s2_thr = np.array([thr[lab] for lab in LABELS])
    pred = {
        "flat": te[cols("flat_", "pred")].values,
        "pipeline": h1 * te[cols("s2_", "pred")].values,
        "pipeline_retuned": h1 * (s2_scores >= s2_thr),
        "oracle_stage1": te.harmful.values[:, None] * te[cols("s2_", "pred")].values,
    }

    table = pd.DataFrame({"support": Y.sum(axis=0)}, index=LABELS)
    for name in SYSTEMS:
        p, r, f, _ = precision_recall_fscore_support(Y, pred[name], average=None, zero_division=0)
        table[f"{name}_P"], table[f"{name}_R"], table[f"{name}_F1"] = p, r, f
    table.loc["MACRO"] = table.mean()
    table.loc["MACRO", "support"] = Y.sum()
    table.round(4).to_csv(OUT / "pipeline_compare_test.csv", index_label="label")

    miss = pd.DataFrame({"positives": Y.sum(axis=0)}, index=LABELS)
    screened = (Y == 1) & (h1 == 0)                            # same for both pipelines: Stage 1 decides it
    miss["missed_by_stage1"] = screened.sum(axis=0)
    for name in ["pipeline", "pipeline_retuned"]:
        missed = (Y == 1) & (pred[name] == 0)
        miss[f"{name}_missed_by_stage2"] = (missed & (h1 == 1)).sum(axis=0)
        miss[f"{name}_stage1_share"] = (miss["missed_by_stage1"] / missed.sum(axis=0).clip(min=1)).round(3)
    miss.to_csv(OUT / "pipeline_miss_attribution.csv", index_label="label")

    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", None)
    print(f"Stage 1 passes {int(te[STAGE1_PRED].sum())} of {len(te)} test comments "
          f"({int(te.harmful.sum())} are truly harmful)\n")
    print("F1 on ALL test comments:")
    print(table[["support"] + [f"{n}_F1" for n in SYSTEMS]].round(3).to_string())
    print("\nRecall:")
    print(table[[f"{n}_R" for n in SYSTEMS]].round(3).to_string())
    print("\nMissed positives (test):")
    print(miss.to_string())
    print("\nLaTeX (F1 / recall):")
    latex = table[["support"] + [f"{n}_{k}" for n in SYSTEMS for k in ("F1", "R")]].copy()
    latex["support"] = latex["support"].astype(int)
    print(latex.to_latex(float_format="%.3f"))


if __name__ == "__main__":
    main()
