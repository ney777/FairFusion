"""Discrete NSGA-II for FairFusion (Algorithm 2)."""

from dataclasses import dataclass
from math import dist, inf, isfinite
from random import Random


@dataclass(frozen=True, order=True)
class Candidate:
    alpha: float
    eps_a: float
    eps_b: float


@dataclass
class SearchResult:
    scores: dict[Candidate, tuple[float, float, float]]
    population: list[Candidate]
    pareto: list[Candidate]
    selected: list[Candidate]


ALPHAS = tuple(i / 99 for i in range(100))
BUDGETS = tuple(i / 10 for i in range(1, 11))
POPULATION = 20
GENERATIONS = 5
CROSSOVER = 0.1
MUTATION = 0.1


def _dominates(a, b):
    return a != b and all(x <= y for x, y in zip(a, b))


def nondominated_fronts(scores):
    """Peel off successive Pareto fronts, minimizing all three objectives."""
    points = sorted(scores)
    beaten = {c: [] for c in points}
    count = dict.fromkeys(points, 0)
    for i, a in enumerate(points):
        for b in points[i + 1 :]:
            if _dominates(scores[a], scores[b]):
                beaten[a].append(b)
                count[b] += 1
            elif _dominates(scores[b], scores[a]):
                beaten[b].append(a)
                count[a] += 1

    front = [c for c in points if count[c] == 0]
    layers = []
    while front:
        layers.append(front)
        following = []
        for c in front:
            for b in beaten[c]:
                count[b] -= 1
                if count[b] == 0:
                    following.append(b)
        front = sorted(following)
    return layers


def _unit(value, low, high):
    if low == high:
        return 0.0
    if not isfinite(high - low):
        return (value / 2 - low / 2) / (high / 2 - low / 2)
    return (value - low) / (high - low)


def crowding_distance(front, scores):
    if len(front) <= 2:
        return dict.fromkeys(front, inf)
    distances = dict.fromkeys(front, 0.0)
    for axis in range(3):
        order = sorted(front, key=lambda c: (scores[c][axis], c))
        low, high = scores[order[0]][axis], scores[order[-1]][axis]
        if low == high:
            continue
        distances[order[0]] = distances[order[-1]] = inf
        coords = [_unit(scores[c][axis], low, high) for c in order]
        for i, c in enumerate(order[1:-1], 1):
            distances[c] += coords[i + 1] - coords[i - 1]
    return distances


def _fitness(population, scores):
    fitness = {}
    fronts = nondominated_fronts({c: scores[c] for c in population})
    for rank, front in enumerate(fronts):
        for c, distance in crowding_distance(front, scores).items():
            fitness[c] = rank, -distance
    return fitness


def rank_population(scores, top_k=5):
    """Within each front, prefer points closest to the normalized ideal."""
    bounds = [(min(axis), max(axis)) for axis in zip(*scores.values())]

    def preference(c):
        unit = [_unit(v, lo, hi) for v, (lo, hi) in zip(scores[c], bounds)]
        return dist(unit, (0, 0, 0)), c

    fronts = nondominated_fronts(scores)
    return [c for front in fronts for c in sorted(front, key=preference)][:top_k]


def _draw_unseen(seen, rng):
    m = len(BUDGETS)
    size = len(ALPHAS) * m * m
    start = rng.randrange(size)
    for offset in range(size):
        i, rest = divmod((start + offset) % size, m * m)
        j, k = divmod(rest, m)
        c = Candidate(ALPHAS[i], BUDGETS[j], BUDGETS[k])
        if c not in seen:
            return c
    raise ValueError("Grid exhausted")


def _child(parents, fitness, rng):
    def tournament():
        return min(rng.sample(parents, 2), key=fitness.__getitem__)

    a = tournament()
    b = tournament() if rng.random() < CROSSOVER else a
    genes = []
    axes = ALPHAS, BUDGETS, BUDGETS
    for axis, x, y in zip(axes, (a.alpha, a.eps_a, a.eps_b), (b.alpha, b.eps_a, b.eps_b)):
        v = rng.choice((x, y))
        if rng.random() < MUTATION:
            new = rng.choice(axis[:-1])
            v = axis[-1] if new == v else new
        genes.append(v)
    return Candidate(*genes)


def search(evaluate, *, seed=29) -> SearchResult:
    """Search the fusion ratio and both privacy budgets on validation data."""
    rng = Random(seed)
    scores = {}
    parents = []
    mid = ALPHAS[len(ALPHAS) // 2]
    fresh = [
        Candidate(0.0, 0.1, 0.1),
        Candidate(1.0, 1.0, 1.0),
        Candidate(mid, 0.1, 0.1),
        Candidate(mid, 1.0, 1.0),
    ]
    seen = set(fresh)
    for generation in range(GENERATIONS + 1):
        if generation:
            fresh = []
            fitness = _fitness(parents, scores)
            for _ in range(20 * POPULATION):
                child = _child(parents, fitness, rng)
                if child not in seen:
                    fresh.append(child)
                    seen.add(child)
                    if len(fresh) == POPULATION:
                        break
        while len(fresh) < POPULATION:
            c = _draw_unseen(seen, rng)
            fresh.append(c)
            seen.add(c)

        for c in fresh:
            score = tuple(map(float, evaluate(c)))
            if len(score) != 3 or not all(map(isfinite, score)):
                raise ValueError("Expected three finite objectives")
            scores[c] = score

        pool = parents + fresh
        if generation:
            fitness = _fitness(pool, scores)
            rng.shuffle(pool)
            pool.sort(key=fitness.__getitem__)
        parents = pool[:POPULATION]

    # Only the final generation determines the Pareto front and the top five.
    final = {c: scores[c] for c in parents}
    return SearchResult(scores, parents, nondominated_fronts(final)[0], rank_population(final))
