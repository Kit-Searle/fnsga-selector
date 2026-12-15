"""Improved FNSGA feature selection."""

import numpy as np

from ._pareto import ranks_and_distances, survivors


def _insert(seen, mask):
    if mask.any():
        seen.setdefault(mask.tobytes(), mask)


def _fill(seen, size, n, rng):
    """Complete a unique population, including near exhaustion of its search space."""
    for _ in range(4 * (size - len(seen))):
        if len(seen) == size:
            return
        _insert(seen, rng.integers(2, size=n, dtype=bool))
    # Every nonempty mask occurs once. At most size masks need inspection.
    value = 1
    while len(seen) < size:
        bits = np.unpackbits(
            np.frombuffer(value.to_bytes((n + 7) // 8, "little"), dtype=np.uint8),
            bitorder="little",
            count=n,
        )
        _insert(seen, bits.astype(bool))
        value += 1


def _initial(size, importance, params, rng):
    n = len(importance)
    seen = {}
    seeded = min(n, round(size * params["seeding_prop"]))
    for i in np.argsort(-importance, kind="stable")[:seeded]:
        mask = np.zeros(n, dtype=bool)
        mask[i] = True
        _insert(seen, mask)
    if len(seen) < size and round(size * params["ones_prop"]):
        _insert(seen, np.ones(n, dtype=bool))
    _fill(seen, size, n, rng)
    return np.stack(list(seen.values()))


def _tournament(ranks, distances, rng):
    a, b = rng.choice(len(ranks), 2, replace=False)
    if ranks[a] != ranks[b]:
        return a if ranks[a] < ranks[b] else b
    if distances[a] != distances[b]:
        return a if distances[a] > distances[b] else b
    return a if rng.random() < 0.5 else b


def _cross(a, b, cut):
    return (np.concatenate((a[:cut], b[cut:])), np.concatenate((b[:cut], a[cut:])))


def _flip(mask, rng):
    mask[rng.integers(len(mask))] ^= True
    return mask


def _offspring(pop, ranks, distances, size, params, rng):
    if not size:
        return []
    n = pop.shape[1]
    pc, pm = params["crossover_prob"], params["mutation_prob"]
    seen = {}
    for _ in range(4 * size):
        draw = rng.random()
        a = pop[_tournament(ranks, distances, rng)]
        b = pop[_tournament(ranks, distances, rng)]
        if draw < pc:
            candidates = _cross(a, b, rng.integers(1, n))
            for child in candidates:
                if rng.random() < pm:
                    _flip(child, rng)
        else:
            candidates = [~a, ~b]
        for child in candidates:
            _insert(seen, child)
            if len(seen) == size:
                return list(seen.values())
    _fill(seen, size, n, rng)
    return list(seen.values())


def _local(pop, weights, size, rng):
    # Shift signed metrics to avoid reversing probabilities for negative R².
    weights = weights - min(0.0, weights.min())
    per_move = min(len(pop), size // 4)
    children = {}
    for move in ("add", "remove", "swap"):
        for i in rng.choice(len(pop), per_move, replace=False):
            mask = pop[i]
            total = weights[mask].sum()
            if total <= 0:
                continue
            keep = rng.random(len(mask)) < weights / total
            if move == "add":
                child = mask | keep
            elif move == "remove":
                child = mask & keep
            else:
                child = keep
            _insert(children, child)

    merge_size = size - 3 * per_move
    parents = rng.choice(len(pop), min(len(pop), merge_size), replace=False)
    merged = {}
    for j, a in enumerate(parents):
        for b in parents[j + 1 :]:
            _insert(merged, pop[a] | pop[b])
            if len(merged) == merge_size:
                children.update(merged)
                return list(children.values())
    children.update(merged)
    return list(children.values())


def search(evaluator, params, rng):
    """Evolve the population, recording every scored subset in the evaluator."""
    size = params["population_size"]
    importance = (
        evaluator.importances()
        if round(size * params["seeding_prop"])
        else np.ones(evaluator.n_features)
    )
    pop = _initial(size, importance, params, rng)
    objectives = evaluator.objectives(pop)
    generations = params["generations"]
    fractions = np.geomspace(params["ls_start"], params["ls_end"], generations)
    for fraction in fractions:
        ranks, distances = ranks_and_distances(objectives)
        pareto = pop[ranks == 0]
        # Local search rewards features from masks with smaller first objectives.
        weights = pop.T @ -objectives[:, 0]
        local_size = round(size * fraction)
        children = _offspring(pop, ranks, distances, size - local_size, params, rng)
        weights /= np.maximum(1, pop.sum(axis=0))
        children.extend(_local(pareto, weights, local_size, rng))
        rng.shuffle(children)
        seen = {mask.tobytes(): mask for mask in pop}
        for child in children:
            _insert(seen, child)
        pop = np.stack(list(seen.values()))
        objectives = evaluator.objectives(pop)
        keep = survivors(objectives, size)
        pop, objectives = pop[keep], objectives[keep]
