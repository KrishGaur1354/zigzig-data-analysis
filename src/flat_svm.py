"""Person 3 / Flat baseline: one model that predicts all six labels for EVERY comment, with no Stage 1 screening.

Same features and SVM as Stage 2 (imported from stage2_svm.py, C and class weight read from
outputs/stage2_config.json), so the only difference from the pipeline is the two-stage design.

Training data: every ground-truth harmful train comment plus a random sample of harmless train comments
(--neg-ratio harmless per harmful, default 2, i.e. ~311k comments). The full train split (~1.26M comments
x 403k word+char features) does not fit in laptop memory. The thresholds are tuned on the FULL validation
split, which corrects for the class balance shifted by the sampling.

Thresholds: one per label, the exact max-F1 threshold on ALL validation comments. stage2_svm.best_threshold
searches the 1%-99% score quantiles, which is fine among harmful comments but not here: threat is ~0.2% of
all comments, so its best threshold lies above the 99th percentile.

Outputs (outputs/):
  flat_scores_{val,test}.csv.gz  id, split, harmful_gt, score_<label>, pred_<label> for every val/test comment
                                 (same layout as stage2_scores_*.csv.gz)
  flat_thresholds.json           per-label thresholds tuned on validation
  flat_metrics_test.csv          per-label P/R/F1/AP on ALL test comments, plus F1 on GT-harmful test comments
                                 (comparable with stage2_metrics_test.csv)
  flat_config.json               settings and model size

Usage:  cd src && python flat_svm.py [--neg-ratio 2]
"""
import argparse
import json
import time

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score

from common import LABELS, OUT, SEED, load
from stage2_svm import FEATURES, Featurizer, fit_ovr, scores

CHUNK = 40_000  # comments per transform/score batch (memory)


def best_threshold_exact(y, s, extra_fn=0):
    """Threshold t that maximises F1 of the rule `s >= t`, searched over every distinct score.

    extra_fn: positives the rule can never catch (e.g. comments Stage 1 screened out). They count as
    false negatives, so the threshold maximises the F1 of the whole pipeline, not of the subset.
    """
    y = np.asarray(y, dtype=int)
    s = np.asarray(s, dtype=float)
    n_pos = int(y.sum()) + int(extra_fn)
    if len(s) == 0 or n_pos == 0:
        return float(s.max()) + 1.0 if len(s) else 0.0  # nothing to find: predict no positives
    order = np.argsort(-s, kind="mergesort")
    s_sorted, y_sorted = s[order], y[order]
    tp = np.cumsum(y_sorted)
    fp = np.cumsum(1 - y_sorted)
    last_of_tie = np.r_[s_sorted[1:] != s_sorted[:-1], True]  # cut only between different scores
    tp, fp, t = tp[last_of_tie], fp[last_of_tie], s_sorted[last_of_tie]
    f1 = 2 * tp / (2 * tp + fp + (n_pos - tp))
    return float(t[int(np.argmax(f1))])


def chunked_scores(models, fz, texts):
    return np.vstack([scores(models, fz.transform(texts.iloc[i:i + CHUNK])) for i in range(0, len(texts), CHUNK)])


def save_scores(d, S, thr, name):
    o = pd.DataFrame({"id": d.id.values, "split": name, "harmful_gt": d.harmful.values})
    for j, lab in enumerate(LABELS):
        o[f"score_{lab}"] = S[:, j].round(4)
        o[f"pred_{lab}"] = (S[:, j] >= thr[j]).astype(int)
    o.to_csv(OUT / f"flat_scores_{name}.csv.gz", index=False)
    print(f"saved flat_scores_{name}.csv.gz  ({len(o)} rows)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--neg-ratio", type=float, default=2.0, help="harmless train comments sampled per harmful one")
    args = ap.parse_args()

    cfg = json.load(open(OUT / "stage2_config.json"))
    C, cw = float(cfg["C"]), cfg["class_weight"]

    t0 = time.time()
    df = load()
    tr = df[df.split == "train"]
    tr_h, tr_n = tr[tr.harmful == 1], tr[tr.harmful == 0]
    n_neg = min(len(tr_n), int(round(args.neg_ratio * len(tr_h))))
    tr_s = pd.concat([tr_h, tr_n.sample(n=n_neg, random_state=SEED)]).sample(frac=1, random_state=SEED)
    va, te = df[df.split == "val"], df[df.split == "test"]
    print(f"flat training set: {len(tr_h)} harmful + {n_neg} harmless = {len(tr_s)}  "
          f"(of {len(tr)} train comments)   val={len(va)}  test={len(te)}")
    print(f"SVM settings from Stage 2: C={C}  class_weight={cw}")

    # ---- train: same featurizer and SVM as Stage 2, applied to harmful AND harmless comments
    fz = Featurizer("both")
    Xtr = fz.fit_transform(tr_s.comment_text)
    n_feat = Xtr.shape[1]
    print(f"features: {n_feat}  ({time.time()-t0:.0f}s)", flush=True)
    models = fit_ovr(Xtr, tr_s[LABELS].values, C, cw)
    del Xtr
    print(f"trained 6 SVMs  ({time.time()-t0:.0f}s)", flush=True)

    # ---- thresholds on ALL validation comments
    Sva, Yva = chunked_scores(models, fz, va.comment_text), va[LABELS].values
    thr = np.array([best_threshold_exact(Yva[:, j], Sva[:, j]) for j in range(len(LABELS))])
    json.dump(dict(zip(LABELS, thr.tolist())), open(OUT / "flat_thresholds.json", "w"), indent=2)
    save_scores(va, Sva, thr, "val")

    # ---- test on ALL test comments
    Ste, Yte = chunked_scores(models, fz, te.comment_text), te[LABELS].values
    save_scores(te, Ste, thr, "test")
    harm = te.harmful.values == 1
    rows = []
    for j, lab in enumerate(LABELS):
        y, s = Yte[:, j], Ste[:, j]
        p = s >= thr[j]
        rows.append(dict(label=lab, support=int(y.sum()), threshold=round(thr[j], 3),
                         precision=precision_score(y, p, zero_division=0),
                         recall=recall_score(y, p, zero_division=0),
                         f1=f1_score(y, p, zero_division=0),
                         avg_precision=average_precision_score(y, s) if y.sum() else np.nan,
                         f1_on_harmful=f1_score(y[harm], p[harm], zero_division=0)))
    m = pd.DataFrame(rows)
    m.loc[len(m)] = dict(label="MACRO", support=int(Yte.sum()), **{c: m[c].mean() for c in m.columns[2:]})
    m.round(4).to_csv(OUT / "flat_metrics_test.csv", index=False)
    print("\nTEST, all comments (f1_on_harmful: same model scored on GT-harmful comments only):")
    print(m.round(3).to_string(index=False))

    nnz = sum(int((mm.coef_ != 0).sum()) for mm in models)
    print(f"\ncomplexity: {n_feat} features x 6 binary SVMs = {6*n_feat} weights ({nnz} non-zero)")
    json.dump(dict(features=FEATURES, n_features=n_feat, C=C, class_weight=cw, model="LinearSVC one-vs-rest",
                   trained_on=f"train split: all harmful + {args.neg_ratio:g}x harmless sample "
                              f"({len(tr_h)} + {n_neg} comments, seed {SEED})",
                   thresholds="per-label, exact max-F1 on all val comments",
                   n_weights=6 * n_feat, n_nonzero=nnz),
              open(OUT / "flat_config.json", "w"), indent=2, default=str)
    print(f"done in {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
