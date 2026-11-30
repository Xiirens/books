"""Compare semantic profiles with fitted nonnegative weights."""

import json
from pathlib import Path
import numpy as np
from .semantic_inference import SemanticPredictor
from .semantic_author_metric import explain


class ProfileComparator:

    def __init__(self, model_dir, bundle_file, metric_file, device=None):
        read = lambda p: json.loads(Path(p).read_text(encoding="utf-8"))
        self.bundle = read(bundle_file)
        self.metric = read(metric_file)
        if self.bundle["feature_ids"] != self.metric["feature_ids"]:
            raise ValueError("Profile coordinate mismatch")
        if self.bundle["profile_source_sha256"] != self.metric["profile_sha256"]:
            raise ValueError("Comparison calibrations differ")
        self.predictor = SemanticPredictor(model_dir, device)
        if (
            self.predictor.provenance != self.bundle["model_files_sha256"]
            or self.predictor.provenance != self.metric["model_files_sha256"]
        ):
            raise ValueError("Profile encoder differs from the calibrated checkpoint")

    def compare(self, text_a, text_b, budget=1000):
        if budget != self.bundle["budget_words"]:
            return dict(status="abstain", reason="Word budget differs from the frozen calibration")
        profiles = [self.predictor.book(text, budget) for text in [text_a, text_b]]
        features = [{f["id"]: f for f in p["features"]} for p in profiles]
        ids = self.bundle["feature_ids"]
        values = np.asarray(
            [[p[k]["inverse_weight_mean_score"] for k in ids] for p in features], dtype=float
        )
        if not np.isfinite(values).all():
            return dict(status="abstain", reason="At least one required coordinate unavailable")
        difference = abs(values[0] - values[1])
        distance = float(np.mean(difference))
        threshold = self.bundle["methods"]["mean_inverse_weight_score"]["calibration"]["threshold"]
        model = self.metric["fitted_development_model"]
        result = explain(model, difference)
        contributions = [
            dict(
                id=k,
                a=float(values[0, j]),
                b=float(values[1, j]),
                absolute_difference=float(difference[j]),
                weight=model["weights"][j],
                logit_contribution=result["terms"][j],
            )
            for j, k in enumerate(ids)
        ]
        informative = any((w > 1e-12 for w in model["weights"]))
        return dict(
            status="ok" if informative else "uninformative",
            budget_words=budget,
            feature_ids=ids,
            metric=result,
            unweighted_distance=dict(
                distance=distance, threshold=threshold, same_author=bool(distance <= threshold)
            ),
            contributions=sorted(contributions, key=lambda r: r["logit_contribution"]),
            intercept=model["intercept"],
            model_files_sha256=self.predictor.provenance,
            interpretation="This decision uses the listed semantic coordinates from one fixed encoder. It is distinct from lexical authorship comparison and from the display extractor. Sigmoid score is not a calibrated authorship probability.",
        )
