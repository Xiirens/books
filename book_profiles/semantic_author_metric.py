import numpy as np
from scipy.special import expit


def explain(model, differences):
    differences = np.asarray(differences, dtype=float)
    weights = np.asarray(model["weights"], dtype=float)
    if differences.shape != weights.shape or not np.isfinite(differences).all():
        raise ValueError("Every fitted coordinate must be available")
    if (differences < 0).any():
        raise ValueError("Absolute differences cannot be negative")
    terms = -weights * differences
    logit = float(model["intercept"] + terms.sum())
    return dict(
        logit=logit,
        same_author_score=float(expit(logit)),
        same_author=bool(logit >= 0),
        terms=terms.tolist(),
        score_is_calibrated_probability=False,
    )
