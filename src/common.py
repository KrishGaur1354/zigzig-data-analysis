"""Shared helpers: data loading and the team-wide deterministic split.

Dataset: Jigsaw Unintended Bias in Toxicity Classification (Kaggle 2019), train.csv.
The split is a pure function of the comment `id` (md5 hash), so every teammate
gets the identical train/val/test partition without exchanging files.
"""
import hashlib
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "jigsaw2019" / "train.csv.gz"
OUT = ROOT / "outputs"
OUT.mkdir(exist_ok=True)

# The six labels used by the team. Raw column -> label name. Raw values are fractions of annotators
# who flagged the comment; we binarise at 0.5 (the competition's own convention for `target`).
# `severe_toxicity` is excluded: only 13 of 1,804,874 comments reach 0.5, so it cannot be learned/evaluated.
RAW = {"toxicity": "target", "obscene": "obscene", "identity_attack": "identity_attack",
       "insult": "insult", "threat": "threat", "sexual_explicit": "sexual_explicit"}
LABELS = list(RAW)
THRESH = 0.5
SEED = 42
# 70 / 15 / 15 by hash bucket
VAL_START, TEST_START = 70, 85


def bucket(comment_id: str) -> int:
    return int(hashlib.md5(comment_id.encode()).hexdigest(), 16) % 100


def split_of(comment_id: str) -> str:
    b = bucket(comment_id)
    return "train" if b < VAL_START else ("val" if b < TEST_START else "test")


def load() -> pd.DataFrame:
    df = pd.read_csv(DATA, usecols=["id", "comment_text", *RAW.values()]).dropna(subset=["comment_text"])
    df["id"] = df["id"].astype(str)
    for name, raw in RAW.items():
        df[name] = (df[raw] >= THRESH).astype(int)
    df["split"] = df["id"].map(split_of)
    df["harmful"] = (df[LABELS].sum(axis=1) > 0).astype(int)
    return df[["id", "comment_text", "split", "harmful", *LABELS]]
