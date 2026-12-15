"""NSGA-II ranking for the two minimization objectives (loss, feature count)."""

from bisect import bisect_right

import numpy as np


def fronts(objectives):
    """Group row indices by dominance depth in O(N log N) time."""
    loss, count = objectives.T
    order = np.lexsort((loss, count))
    tails = []
    groups = []
    previous = None
    for i in order:
        pair = (count[i], loss[i])
        # Equal objective pairs cannot dominate one another.
        if pair != previous:
            rank = bisect_right(tails, loss[i])
            if rank == len(tails):
                tails.append(loss[i])
                groups.append([])
            else:
                tails[rank] = loss[i]
            previous = pair
        groups[rank].append(i)
    return [np.asarray(group, dtype=int) for group in groups]


def crowding(objectives):
    distances = np.zeros(len(objectives))
    if len(objectives) <= 2:
        distances[:] = np.inf
        return distances
    for values in objectives.T:
        order = np.argsort(values, kind="stable")
        span = values[order[-1]] - values[order[0]]
        if span > 0:
            distances[order[[0, -1]]] = np.inf
            distances[order[1:-1]] += (values[order[2:]] - values[order[:-2]]) / span
    return distances


def ranks_and_distances(objectives):
    ranks = np.empty(len(objectives), dtype=int)
    distances = np.empty(len(objectives))
    for rank, indices in enumerate(fronts(objectives)):
        ranks[indices] = rank
        distances[indices] = crowding(objectives[indices])
    return ranks, distances


def survivors(objectives, size):
    chosen = []
    for indices in fronts(objectives):
        remaining = size - len(chosen)
        if remaining < len(indices):
            distances = crowding(objectives[indices])
            indices = indices[np.argsort(-distances, kind="stable")[:remaining]]
        chosen.extend(indices)
        if len(chosen) == size:
            break
    return np.asarray(chosen, dtype=int)
