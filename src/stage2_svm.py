"""Person 2 / Stage 2: toxicity sub-labels within harmful comments (Jigsaw Unintended Bias 2019, 6 labels).

One-vs-rest linear SVM (one binary LinearSVC per label) on word + char TF-IDF.
Trained ONLY on ground-truth harmful comments (any of the 6 labels == 1).

Outputs (outputs/):
  stage2_metrics_test.csv       per-label P/R/F1/AP + bootstrap CI, GT-harmful test comments
  stage2_grid.csv               hyper-parameter search on validation
  stage2_thresholds.json        per-label decision thresholds tuned on validation
  stage2_scores_{val,test}.csv.gz  raw SVM scores + 0/1 predictions for EVERY val/test comment
                                (harmless ones included) keyed by `id`  -> Person 3 joins on this
  stage2_config.json            exact feature settings (Person 3 must reuse these)
"""
import json
import time

import numpy as np
import pandas as pd
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score
from sklearn.svm import LinearSVC

from common import LABELS, OUT, SEED, load

FEATURES = dict(
    word=dict(ngram_range=(1, 2), min_df=2, max_features=200_000, sublinear_tf=True,
              strip_accents="unicode", lowercase=True),
    char=dict(analyzer="char_wb", ngram_range=(2, 5), min_df=3, max_features=300_000,
              sublinear_tf=True, lowercase=True),
)


def make_vectorizers(kind="both"):
    v = []
    if kind in ("word", "both"):
        v.append(TfidfVectorizer(**FEATURES["word"]))
    if kind in ("char", "both"):
        v.append(TfidfVectorizer(**FEATURES["char"]))
    return v


class Featurizer:
    def __init__(self, kind="both"):
        self.vecs = make_vectorizers(kind)

    def fit_transform(self, texts):
        return hstack([v.fit_transform(texts) for v in self.vecs]).tocsr()

    def transform(self, texts):
        return hstack([v.transform(texts) for v in self.vecs]).tocsr()


def fit_ovr(X, Y, C, class_weight):
    """One LinearSVC per label."""
    return [LinearSVC(C=C, class_weight=class_weight, random_state=SEED, max_iter=5000, dual=True).fit(X, Y[:, j])
            for j in range(Y.shape[1])]


def scores(models, X):
    return np.column_stack([m.decision_function(X) for m in models])


def best_threshold(s, y):
    """Threshold on SVM score that maximises F1 (searched over candidate score quantiles)."""
    if y.sum() == 0:
        return 0.0
    cand = np.unique(np.quantile(s, np.linspace(0.01, 0.99, 197)))
    best_f, best_t = -1, 0.0
    for t in cand:
        f = f1_score(y, s >= t, zero_division=0)
        if f > best_f:
            best_f, best_t = f, t
    return float(best_t)


def tune_thresholds(S, Y):
    return np.array([best_threshold(S[:, j], Y[:, j]) for j in range(Y.shape[1])])


def per_label_f1(S, Y, thr):
    return np.array([f1_score(Y[:, j], S[:, j] >= thr[j], zero_division=0) for j in range(Y.shape[1])])


def bootstrap_f1_ci(s, y, t, n=1000, seed=SEED):
    rng = np.random.default_rng(seed)
    idx = np.arange(len(y))
    vals = []
    for _ in range(n):
        b = rng.choice(idx, len(idx))
        if y[b].sum() == 0:
            continue
        vals.append(f1_score(y[b], s[b] >= t, zero_division=0))
    return np.percentile(vals, [2.5, 97.5])


def main():
    t0 = time.time()
    df = load()
    tr_h = df[(df.split == "train") & (df.harmful == 1)]
    va_h = df[(df.split == "val") & (df.harmful == 1)]
    te_h = df[(df.split == "test") & (df.harmful == 1)]
    print(f"harmful comments  train={len(tr_h)}  val={len(va_h)}  test={len(te_h)}")
    print("label prevalence among harmful (train):")
    print(tr_h[LABELS].mean().round(3).to_string())

    fz = Featurizer("both")
    Xtr = fz.fit_transform(tr_h.comment_text)
    Xva = fz.transform(va_h.comment_text)
    Xte = fz.transform(te_h.comment_text)
    Ytr, Yva, Yte = (d[LABELS].values for d in (tr_h, va_h, te_h))
    n_feat = Xtr.shape[1]
    print(f"features: {n_feat}  ({time.time()-t0:.0f}s)")

    # ---- hyper-parameter search on validation (macro-F1 at val-tuned thresholds)
    rows = []
    for C in [0.01, 0.03, 0.1, 0.3]:
        for cw in [None, "balanced"]:
            S = scores(fit_ovr(Xtr, Ytr, C, cw), Xva)
            thr = tune_thresholds(S, Yva)
            f = per_label_f1(S, Yva, thr)
            rows.append(dict(C=C, class_weight=str(cw), macro_f1_val=f.mean(), **dict(zip(LABELS, f.round(4)))))
            print(f"  C={C:<5} cw={str(cw):<9} val macro-F1={f.mean():.4f}")
    grid = pd.DataFrame(rows).sort_values("macro_f1_val", ascending=False)
    grid.to_csv(OUT / "stage2_grid.csv", index=False)
    best = grid.iloc[0]
    C, cw = float(best.C), (None if best.class_weight == "None" else best.class_weight)
    print(f"best: C={C} class_weight={cw}")

    # ---- final model: train on train only, thresholds from val, report on test
    models = fit_ovr(Xtr, Ytr, C, cw)
    Sva, Ste = scores(models, Xva), scores(models, Xte)
    thr = tune_thresholds(Sva, Yva)
    json.dump(dict(zip(LABELS, thr.tolist())), open(OUT / "stage2_thresholds.json", "w"), indent=2)

    res = []
    for j, lab in enumerate(LABELS):
        y, s = Yte[:, j], Ste[:, j]
        p = s >= thr[j]
        lo, hi = bootstrap_f1_ci(s, y, thr[j])
        res.append(dict(label=lab, support=int(y.sum()), threshold=round(thr[j], 3),
                        precision=precision_score(y, p, zero_division=0),
                        recall=recall_score(y, p, zero_division=0),
                        f1=f1_score(y, p, zero_division=0), f1_ci_lo=lo, f1_ci_hi=hi,
                        f1_at_thr0=f1_score(y, s >= 0, zero_division=0),
                        avg_precision=average_precision_score(y, s) if y.sum() else np.nan))
    m = pd.DataFrame(res)
    m.loc[len(m)] = dict(label="MACRO", support=int(Yte.sum()), **{c: m[c].mean() for c in m.columns[2:]})
    m.round(4).to_csv(OUT / "stage2_metrics_test.csv", index=False)
    print("\nTEST (ground-truth harmful comments only):")
    print(m.round(3).to_string(index=False))

    # ---- complexity numbers
    nnz = sum(int((mm.coef_ != 0).sum()) for mm in models)
    print(f"\ncomplexity: {n_feat} features x 6 binary SVMs = {6*n_feat} weights ({nnz} non-zero)")

    # ---- save scores for EVERY val/test comment so Person 3 can chain Stage 1 -> Stage 2
    for name in ("val", "test"):
        d = df[df.split == name]
        S = np.vstack([scores(models, fz.transform(d.comment_text.iloc[i:i + 40_000]))  # chunked: memory
                       for i in range(0, len(d), 40_000)])
        o = pd.DataFrame({"id": d.id.values, "split": name, "harmful_gt": d.harmful.values})
        for j, lab in enumerate(LABELS):
            o[f"score_{lab}"] = S[:, j].round(4)
            o[f"pred_{lab}"] = (S[:, j] >= thr[j]).astype(int)
        o.to_csv(OUT / f"stage2_scores_{name}.csv.gz", index=False)
        print(f"saved stage2_scores_{name}.csv.gz  ({len(o)} rows, {time.time()-t0:.0f}s)", flush=True)

    json.dump(dict(features=FEATURES, n_features=n_feat, C=C, class_weight=cw, model="LinearSVC one-vs-rest",
                   trained_on="train split, ground-truth harmful comments only",
                   thresholds="per-label, max-F1 on val harmful comments"),
              open(OUT / "stage2_config.json", "w"), indent=2, default=str)
    print(f"done in {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
