"""Private model fusion for two equal-width MLPs."""

import hashlib
import math
from copy import deepcopy

import torch
from scipy.optimize import linear_sum_assignment
from torch import nn


class MLP(nn.Module):
    def __init__(self, features, width):
        super().__init__()
        self.hidden = nn.Linear(features, width)
        self.relu = nn.ReLU()
        self.output = nn.Linear(width, 1)

    def forward(self, x):
        return self.output(self.relu(self.hidden(x)))


def _perturb(model, epsilon, rng, *, source, delta=0.1):
    if not math.isfinite(epsilon) or epsilon <= 0:
        raise ValueError("Expected a positive privacy budget")
    base = math.sqrt(2 * (math.log(1.25) - math.log(delta))) / epsilon
    layers = len(list(model.parameters()))
    for layer in (model.hidden, model.output):
        w = layer.weight
        rows, cols = w.shape
        scale = layers / rows if source else 1 / (rows + cols)
        sigma = base * math.sqrt(rows) * abs(w.mean().item()) * scale
        if sigma:
            noise = torch.randn(w.shape, generator=rng, dtype=w.dtype)
            w.add_(noise.to(w.device), alpha=sigma)


def _align(a, b):
    # For uniform marginals, squared-distance OT reduces to a linear assignment.
    score = b.hidden.weight.double() @ a.hidden.weight.double().T
    score += torch.outer(b.hidden.bias.double(), a.hidden.bias.double())
    _, order = linear_sum_assignment(score.cpu().numpy(), maximize=True)
    order = torch.as_tensor(order, device=a.hidden.weight.device)
    a.hidden.weight.copy_(a.hidden.weight[order])
    a.hidden.bias.copy_(a.hidden.bias[order])
    a.output.weight.copy_(a.output.weight[:, order])


@torch.no_grad()
def fuse(a, b, candidate, *, seed=29, private=True):
    """Align A to B and give the aligned model weight alpha."""
    alpha, ea, eb = candidate.alpha, candidate.eps_a, candidate.eps_b
    if not 0 <= alpha <= 1 or a.hidden.weight.shape != b.hidden.weight.shape:
        raise ValueError("Expected matching MLPs and an alpha in [0, 1]")
    model = deepcopy(a).eval()
    if private:
        # The same candidate must replay exactly after selection.
        key = f"{seed}:{float(alpha).hex()}:{float(ea).hex()}:{float(eb).hex()}"
        value = int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], "big")
        rng = torch.Generator().manual_seed(value % (2**63))
        _perturb(model, ea, rng, source=True)
    _align(model, b)
    for x, y in zip(model.parameters(), b.parameters(), strict=True):
        x.lerp_(y, 1 - alpha)
    if private:
        _perturb(model, eb, rng, source=False)
    return model
