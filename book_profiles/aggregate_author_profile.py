"""Aggregate book profiles with equal book weights."""

import argparse
import json
from pathlib import Path
import numpy as np


def aggregate(books, value_field="positive_fraction"):
    """Each book supplies {book_id,features:[{id,positive_fraction,...}]}.

    A long book gets no larger weight. Missing coordinates remain missing.
    Ranges describe observed books, not a confidence interval for the author.
    """
    if not books:
        raise ValueError("At least one book required")
    if value_field not in ["positive_fraction", "inverse_weight_mean_score"]:
        raise ValueError("Choose a supported frequency measurement")
    ids = [b["book_id"] for b in books]
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate book identifiers")
    for b in books:
        feature_ids = [f["id"] for f in b["features"]]
        if len(set(feature_ids)) != len(feature_ids):
            raise ValueError("Duplicate feature identifiers")
    keys = sorted({f["id"] for b in books for f in b["features"]})
    features = []
    for k in keys:
        values = []
        available = []
        units = set()
        for b in books:
            f = next((f for f in b["features"] if f["id"] == k), None)
            if f is None or f.get(value_field) is None:
                continue
            if not np.isfinite(f[value_field]) or not 0 <= f[value_field] <= 1:
                raise ValueError("Feature frequencies must be finite and in [0,1]")
            units.add(f.get("measurement_unit", "sentence"))
            values.append(f[value_field])
            available.append(b["book_id"])
        if len(units) > 1:
            raise ValueError("Cannot average sentence frequencies and window presence")
        n = len(values)
        features.append(
            dict(
                id=k,
                books_available=n,
                book_ids=available,
                measurement_unit=next(iter(units)) if units else None,
                mean=float(np.mean(values)) if n else None,
                observed_min=float(min(values)) if n else None,
                observed_max=float(max(values)) if n else None,
                between_book_sd=float(np.std(values, ddof=1)) if n > 1 else None,
                status="multiple_books" if n > 1 else "single_book_only" if n else "no_measurement",
            )
        )
    return dict(
        book_ids=ids,
        book_count=len(ids),
        weighting="equal weight per book",
        value_field=value_field,
        features=features,
        interpretation="Summary of available works; observed ranges are not confidence intervals and do not establish genre independence or personality traits.",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("input", type=Path)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument(
        "--value-field",
        choices=["positive_fraction", "inverse_weight_mean_score"],
        default="positive_fraction",
    )
    args = p.parse_args()
    result = aggregate(json.loads(args.input.read_text(encoding="utf-8")), args.value_field)
    args.output.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
