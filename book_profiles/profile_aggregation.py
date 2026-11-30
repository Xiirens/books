"""Transparent score transforms used when forming a text-level profile."""


def inverse_positive_weight(score, positive_weight):
    """Invert the ideal positive-weighted BCE optimum.

    If q is a posterior and w the positive loss weight, the ideal weighted
    score is p=w*q/(w*q+1-q). Solving for q gives this expression. Applying
    it to a finite model is a diagnostic correction, not proof of calibration.
    """
    return score / (positive_weight + (1 - positive_weight) * score)
