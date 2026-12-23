"""Binary classification with two subgroups."""

from fractions import Fraction

import numpy as np
import torch
from scipy.stats import rankdata


def auc(y, scores):
    # Count twice the wins so a tied pair counts as one. Keep AUC differences exact.
    n = int(np.count_nonzero(y))
    if not 0 < n < len(y):
        raise ValueError("Each group must contain both classes")
    ranks = rankdata(scores.astype(np.float64))[y == 1]
    wins = int((2 * ranks).sum(dtype=np.int64)) - n * (n + 1)
    return Fraction(wins, 2 * n * (len(y) - n))


@torch.no_grad()
def evaluate(model, data):
    x, labels, groups = data
    scores = model(x).flatten().cpu().numpy()
    y, g = labels.ravel().cpu().numpy(), groups.ravel().cpu().numpy()
    if not (len(y) == len(g) == len(scores) and np.isfinite(scores).all()):
        raise ValueError("Expected finite scores and matching sample counts")
    if not np.isin(y, [0, 1]).all() or not np.isin(g, [0, 1]).all():
        raise ValueError("Labels and groups must be binary")
    a, b = (auc(y[g == i], scores[g == i]) for i in (0, 1))
    return {"auc": auc(y, scores), "worst": min(a, b), "gap": abs(a - b)}


def mean(rows):
    rows = list(rows)
    return {k: sum(row[k] for row in rows) / len(rows) for k in rows[0]}


def histogram(model):
    weights = torch.cat([p.detach().flatten() for p in model.parameters()]).cpu().numpy()
    return np.histogram(weights.clip(-0.1, 0.1), bins=256, range=(-0.1, 0.1))[0]
