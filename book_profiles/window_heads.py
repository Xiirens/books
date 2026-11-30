import numpy as np

IDS = [i for i in range(1, 54) if i != 28]


def predict(models, x):
    result = np.full((len(x), len(IDS)), np.nan)
    for j, m in enumerate(models):
        if m is not None:
            result[:, j] = m.predict_proba(x)[:, 1]
    return result
