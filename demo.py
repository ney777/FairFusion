"""Run FairFusion on two synthetic sites."""

import torch
from torch.nn import functional as F

from fairfusion import MLP, evaluate, fuse, mean, select


def sample(n0, n1, seed):
    """Each subgroup has balanced labels and a different signal strength."""
    rng = torch.Generator().manual_seed(seed)
    group = torch.tensor([0] * n0 + [1] * n1)
    label = torch.arange(len(group)) % 2
    x = torch.randn(len(group), 16, generator=rng)
    x[:, :3] += ((2 * label - 1) * (0.9 - 0.3 * group))[:, None]
    x[:, 3:6] += (2 * group - 1)[:, None]
    return x, label.float(), group


def train(data, seed):
    torch.manual_seed(seed)
    x, label, _ = data
    model = MLP(x.size(1), 32)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    for _ in range(40):
        loss = F.binary_cross_entropy_with_logits(model(x).flatten(), label)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return model.eval()


def main():
    torch.set_num_threads(1)
    seed = 29
    a = train(sample(320, 80, 1), seed)
    b = train(sample(80, 320, 2), seed + 1)
    result = select(a, b, sample(80, 20, 3), sample(20, 80, 4), seed=seed)

    test = sample(200, 200, 5)
    rows = [evaluate(fuse(a, b, c, seed=seed), test) for c in result.selected]
    print("FairFusion | Synthetic test set | Top 5 mean")
    for name, value in mean(rows).items():
        print(f"{name.upper():>6}  {float(value):.4f}")


if __name__ == "__main__":
    main()
