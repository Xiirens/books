"""Prepare labels, masks and training support for local features."""

import numpy as np
import torch
from sklearn.metrics import (
    balanced_accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from .feature_schema import FEATURE_IDS
from .text_encoding import encode_example


def eligible_features(rows, min_class=15):
    result = []
    for k in FEATURE_IDS:
        key = str(k)
        vals = [r["labels"][key] for r in rows]
        pos = sum((v == 1 for v in vals))
        neg = sum((v == 0 for v in vals))
        raw = [r["raw_labels"][key] for r in rows]
        both = sum((a is not None and b is not None for a, b in raw))
        agree = sum((a is not None and a == b for a, b in raw))
        coverage = (pos + neg) / len(rows) if rows else 0
        agreement = agree / both if both else 0
        active = pos >= min_class and neg >= min_class and (coverage >= 0.7) and (agreement >= 0.8)
        result.append(
            dict(
                id=k,
                positive=pos,
                negative=neg,
                unknown=len(rows) - pos - neg,
                consensus_coverage=coverage,
                known_rater_agreement=agreement,
                active=active,
            )
        )
    return result


def label_arrays(rows):
    y = np.asarray(
        [
            [
                0.0 if r["labels"][str(k)] is None else float(r["labels"][str(k)])
                for k in FEATURE_IDS
            ]
            for r in rows
        ],
        dtype=np.float32,
    )
    mask = np.asarray(
        [[r["labels"][str(k)] is not None for k in FEATURE_IDS] for r in rows], dtype=np.float32
    )
    return (y, mask)


def masked_bce(logits, targets, mask, pos_weight):
    loss = torch.nn.functional.binary_cross_entropy_with_logits(
        logits, targets, reduction="none", pos_weight=pos_weight
    )
    denominator = mask.sum()
    if denominator.item() == 0:
        return logits.sum() * 0
    return (loss * mask).sum() / denominator


def score_predictions(rows, scores, active):
    y, mask = label_arrays(rows)
    stats = []
    for j, k in enumerate(FEATURE_IDS):
        use = (mask[:, j] > 0) & np.isfinite(scores[:, j])
        yt = y[use, j]
        p = scores[use, j]
        pred = p >= 0.5
        if not active[j] or not len(yt):
            stats.append(dict(id=k, status="unsupported", known=int(use.sum())))
            continue
        both = len(set(yt)) == 2
        stats.append(
            dict(
                id=k,
                status="ok" if both else "single_class_validation",
                known=len(yt),
                positive=int(yt.sum()),
                negative=int(len(yt) - yt.sum()),
                balanced_accuracy=float(balanced_accuracy_score(yt, pred)) if both else None,
                roc_auc=float(roc_auc_score(yt, p)) if both else None,
                positive_f1=float(f1_score(yt, pred, zero_division=0)),
                precision=float(precision_score(yt, pred, zero_division=0)),
                recall=float(recall_score(yt, pred, zero_division=0)),
            )
        )
    valid = [r for r in stats if r.get("balanced_accuracy") is not None]
    return dict(
        macro_balanced_accuracy=(
            float(np.mean([r["balanced_accuracy"] for r in valid])) if valid else None
        ),
        macro_positive_f1=float(np.mean([r["positive_f1"] for r in valid])) if valid else None,
        evaluated_features=len(valid),
        per_feature=stats,
        threshold=0.5,
    )
