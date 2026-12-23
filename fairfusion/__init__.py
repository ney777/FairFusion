import numpy as np

from .fusion import MLP, fuse
from .metrics import evaluate, histogram, mean
from .nsga import search

__all__ = ["MLP", "evaluate", "fuse", "mean", "select"]


def select(a, b, val_a, val_b, *, seed=29):
    """Select on the two validation sets. All three objectives are minimized."""
    references = {}

    def summarize(model):
        return histogram(model), mean(evaluate(model, data) for data in (val_a, val_b))

    def objectives(c):
        if c.alpha not in references:
            references[c.alpha] = summarize(fuse(a, b, c, private=False))
        ref_hist, ref = references[c.alpha]
        hist, scores = summarize(fuse(a, b, c, seed=seed))
        overlap = np.minimum(ref_hist, hist).sum() / ref_hist.sum()
        loss = ref["auc"] - scores["auc"]
        bias = scores["gap"] - scores["worst"]
        return float(overlap), float(loss), float(bias)

    return search(objectives, seed=seed)
