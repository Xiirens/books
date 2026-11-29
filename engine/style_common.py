"""Shared data loading and evaluation functions."""
from __future__ import annotations

import hashlib
import json
import sys
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit

ROOT = Path(__file__).resolve().parent
FEATURES = {
    "Formal / Informal": ("Формальность", "формальный", "неформальный"),
    "Polite / Impolite": ("Вежливость", "вежливый", "невежливый"),
    "Certain / Uncertain": ("Определённость", "определённый", "с оговорками"),
    "Complex / Simple": ("Сложность предложений", "сложный", "простой"),
    "Positive / Negative": ("Тональность", "положительная", "отрицательная"),
}
SEED = 42


def utf8_console():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")


def save_json(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def canonical(text):
    # Preserve capitalization/punctuation: these can encode style.
    return " ".join(unicodedata.normalize("NFC", str(text)).split())


def text_set(df):
    return set(df.positive.map(canonical)) | set(df.negative.map(canonical))


def connected_groups(df):
    parent = list(range(len(df)))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    seen = {}
    for i, row in enumerate(df.itertuples()):
        for text in (row.positive, row.negative):
            key = canonical(text)
            if key in seen:
                parent[root(i)] = root(seen[key])
            else:
                seen[key] = i
    return np.array([root(i) for i in range(len(df))])


def prepare_data():
    metadata = json.loads((ROOT / "data/raw/source.json").read_text(encoding="utf-8"))
    frames = []
    for name in ("train", "test"):
        path = ROOT / f"data/raw/{name}.parquet"
        metadata[f"{name}_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        df = pd.read_parquet(path).dropna(subset=["positive", "negative", "feature"])
        df["feature"] = df.feature.str.strip()
        df = df[df.feature.isin(FEATURES)].copy()
        before = len(df)
        for col in ("positive", "negative"):
            df[col] = df[col].map(canonical)
        df = df[(df.positive != "") & (df.negative != "") & (df.positive != df.negative)]
        df = df.drop_duplicates(["positive", "negative", "feature"]).reset_index(drop=True)
        df["pair_id"] = [hashlib.sha256(json.dumps(row, ensure_ascii=False).encode()).hexdigest()
                         for row in df[["positive", "negative", "feature"]].values.tolist()]
        metadata[f"{name}_removed"] = before - len(df)
        frames.append(df)
    official_train, test = frames
    held = text_set(test)
    overlap = official_train.positive.isin(held) | official_train.negative.isin(held)
    metadata["train_removed_test_overlap"] = int(overlap.sum())
    official_train = official_train[~overlap].reset_index(drop=True)
    groups = connected_groups(official_train)
    for offset in range(100):
        split = GroupShuffleSplit(n_splits=1, test_size=.2, random_state=SEED + offset)
        a, b = next(split.split(official_train, groups=groups))
        train, val = official_train.iloc[a].copy(), official_train.iloc[b].copy()
        if set(train.feature) == set(val.feature) == set(FEATURES):
            break
    else:
        raise ValueError("Cannot create a split with all selected features.")
    assert not (text_set(train) & text_set(val))
    assert not (text_set(train) & text_set(test))
    assert not (text_set(val) & text_set(test))
    dest = ROOT / "data/prepared"
    dest.mkdir(parents=True, exist_ok=True)
    for name, df in (("train", train), ("validation", val), ("test", test)):
        df.reset_index(drop=True).to_csv(dest / f"{name}.csv", index=False)
        metadata[f"{name}_pairs_per_feature"] = df.feature.value_counts().to_dict()
    metadata.update(split_seed=SEED + offset, features=list(FEATURES),
                    limitation="Synthetic labels; no author/time labels; near-duplicate/topic leakage not ruled out.")
    save_json(dest / "manifest.json", metadata)
    return train.reset_index(drop=True), val.reset_index(drop=True), test.reset_index(drop=True)


def load_prepared():
    return tuple(pd.read_csv(ROOT / f"data/prepared/{s}.csv") for s in ("train", "validation", "test"))


def evaluate(df, pos_logits, neg_logits, method, split):
    """Arrays N x K. Score ONLY the observed feature of each pair."""
    records, predictions = [], []
    for k, feature in enumerate(FEATURES):
        mask = (df.feature == feature).to_numpy()
        a, b = pos_logits[mask, k], neg_logits[mask, k]
        if len(a) == 0:
            continue
        y = np.r_[np.ones(len(a)), np.zeros(len(b))]
        scores = np.r_[a, b]
        records.append(dict(method=method, split=split, feature=feature,
                            n_pairs=len(a), pair_accuracy=float(np.mean((a > b) + .5 * (a == b))),
                            observed_f1=float(f1_score(y, scores >= 0, zero_division=0)),
                            observed_auc=float(roc_auc_score(y, scores))))
        rows = df.loc[mask].copy()
        rows["positive_logit"], rows["negative_logit"] = a, b
        rows["correct_order"] = a > b
        predictions.append(rows)
    return pd.DataFrame(records), pd.concat(predictions, ignore_index=True)


def sigmoid(logits):
    return 1 / (1 + np.exp(-np.clip(logits, -50, 50)))
