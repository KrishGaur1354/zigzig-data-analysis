"""Person 2 / Stage 2 extra experiments (guideline items B, C, D):
  1. feature ablation   word-only / char-only / word+char
  2. learning curve     fraction of harmful training data (2 random subsets each)
  3. baselines          Multinomial NB and kNN (cosine) on the same task / thresholds protocol
  4. top features       strongest word-TF-IDF weights per label (interpretability, rare labels)
Everything uses the SAME protocol as the main run: train on harmful-train, thresholds tuned on
harmful-val, metrics reported on harmful-test.
"""
import json
import time

import numpy as np
import pandas as pd
from sklearn.naive_bayes import MultinomialNB
from sklearn.neighbors import NearestNeighbors

from common import LABELS, OUT, SEED, load
from stage2_svm import Featurizer, fit_ovr, per_label_f1, scores, tune_thresholds

cfg = json.load(open(OUT / "stage2_config.json"))
C, CW = cfg["C"], cfg["class_weight"]


def evaluate(S_va, S_te, Yva, Yte):
    thr = tune_thresholds(S_va, Yva)
    return per_label_f1(S_te, Yte, thr)


def row(name, f, **extra):
    return dict(method=name, macro_f1=f.mean(), **dict(zip(LABELS, f.round(4))), **extra)


def main():
    t0 = time.time()
    df = load()
    tr, va, te = (df[(df.split == s) & (df.harmful == 1)] for s in ("train", "val", "test"))
    Ytr, Yva, Yte = (d[LABELS].values for d in (tr, va, te))
    rows = []

    # ---- 1. feature ablation + 3. baselines share the featurisers
    feats = {}
    for kind in ("word", "char", "both"):
        fz = Featurizer(kind)
        feats[kind] = (fz, fz.fit_transform(tr.comment_text), fz.transform(va.comment_text), fz.transform(te.comment_text))
        _, Xtr, Xva, Xte = feats[kind]
        ms = fit_ovr(Xtr, Ytr, C, CW)
        f = evaluate(scores(ms, Xva), scores(ms, Xte), Yva, Yte)
        rows.append(row(f"SVM {kind}", f, n_features=Xtr.shape[1]))
        print(f"SVM {kind:<5} macro-F1={f.mean():.4f}  ({time.time()-t0:.0f}s)", flush=True)

    _, Xtr, Xva, Xte = feats["word"]
    nb = [MultinomialNB(alpha=0.1).fit(Xtr, Ytr[:, j]) for j in range(6)]
    sc = lambda X: np.column_stack([(m.predict_log_proba(X)[:, 1] - m.predict_log_proba(X)[:, 0]) for m in nb])
    f = evaluate(sc(Xva), sc(Xte), Yva, Yte)
    rows.append(row("Multinomial NB (word tf-idf)", f, n_features=Xtr.shape[1]))
    print(f"NB macro-F1={f.mean():.4f}")

    # kNN is O(n_train) per query, so (for both kNN and the SVM it is compared with) we evaluate on a
    # fixed random 5k subset of the harmful val/test comments.
    rng0 = np.random.default_rng(SEED)
    iv, it = rng0.choice(len(Yva), 5000, replace=False), rng0.choice(len(Yte), 5000, replace=False)
    _, Xtr_w, Xva_w, Xte_w = feats["word"]
    knn = NearestNeighbors(n_neighbors=25, metric="cosine", algorithm="brute", n_jobs=-1).fit(Xtr_w)

    def knn_scores(X):
        d, i = knn.kneighbors(X)
        w = 1.0 - d  # cosine similarity as vote weight
        return np.stack([(w * Ytr[i][:, :, j]).sum(1) / (w.sum(1) + 1e-9) for j in range(6)], 1)

    f = evaluate(knn_scores(Xva_w[iv]), knn_scores(Xte_w[it]), Yva[iv], Yte[it])
    rows.append(row("kNN k=25 (word tf-idf, cosine) [5k eval subset]", f, n_features=Xtr_w.shape[1]))
    print(f"kNN macro-F1={f.mean():.4f}  ({time.time()-t0:.0f}s)", flush=True)
    _, Xtr, Xva, Xte = feats["both"]
    ms = fit_ovr(Xtr, Ytr, C, CW)
    f = evaluate(scores(ms, Xva[iv]), scores(ms, Xte[it]), Yva[iv], Yte[it])
    rows.append(row("SVM word+char [same 5k eval subset]", f, n_features=Xtr.shape[1]))
    pd.DataFrame(rows).round(4).to_csv(OUT / "stage2_ablation_baselines.csv", index=False)

    # ---- 2. learning curve (vectoriser fit on full harmful-train; unsupervised, so no label leakage)
    rng = np.random.default_rng(SEED)
    lc = []
    for frac in (0.01, 0.05, 0.1, 0.25, 0.5, 1.0):
        for rep in range(1 if frac == 1.0 else 2):
            idx = rng.choice(len(Ytr), int(frac * len(Ytr)), replace=False)
            Y = Ytr[idx]
            keep = Y.sum(0) >= 2  # a label needs >= 2 positives to train; else score = -inf
            ms = {}
            for j in range(6):
                if keep[j]:
                    from sklearn.svm import LinearSVC
                    ms[j] = LinearSVC(C=C, class_weight=CW, random_state=SEED, dual=True, max_iter=5000).fit(Xtr[idx], Y[:, j])
            S = lambda X: np.column_stack([ms[j].decision_function(X) if j in ms else np.full(X.shape[0], -9.0) for j in range(6)])
            f = evaluate(S(Xva), S(Xte), Yva, Yte)
            lc.append(dict(fraction=frac, n_train=len(idx), rep=rep, macro_f1=f.mean(), **dict(zip(LABELS, f.round(4)))))
        print(f"learning curve frac={frac}  ({time.time()-t0:.0f}s)")
    lc = pd.DataFrame(lc)
    lc.to_csv(OUT / "stage2_learning_curve.csv", index=False)
    print(lc.groupby("fraction")[["macro_f1"] + LABELS].mean().round(3).to_string())

    # ---- 4. top word features per label
    fz, Xtr, _, _ = feats["word"]
    ms = fit_ovr(Xtr, Ytr, C, CW)
    vocab = np.array(fz.vecs[0].get_feature_names_out())
    with open(OUT / "stage2_top_features.txt", "w", encoding="utf-8") as fh:
        for j, lab in enumerate(LABELS):
            top = np.argsort(ms[j].coef_[0])[::-1][:15]
            fh.write(f"{lab}: " + ", ".join(vocab[top]) + "\n")
    print(open(OUT / "stage2_top_features.txt", encoding="utf-8").read())
    print(f"done in {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
