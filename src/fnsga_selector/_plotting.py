"""Matplotlib views of an already fitted Pareto front."""

from collections import Counter

import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator

_TEAL = "#176b72"
_ORANGE = "#a84613"


def _new_axes(figsize):
    from matplotlib import pyplot as plt

    _, ax = plt.subplots(figsize=figsize, layout="constrained")
    return ax


def plot_front(front, best, ax, score_label):
    if ax is None:
        ax = _new_axes((6, 4))
    counts = Counter((len(subset.indices), subset.score) for subset in front)
    sizes, scores = zip(*counts)
    ax.scatter(sizes, scores, s=38, color=_TEAL, label="Pareto subsets", zorder=3)
    ax.scatter(
        len(best.indices),
        best.score,
        s=140,
        facecolors="none",
        edgecolors=_ORANGE,
        linewidths=1.8,
        label="Selected subset",
        zorder=4,
    )
    for point, count in counts.items():
        if count > 1:
            ax.annotate(f"×{count}", point, xytext=(7, 6), textcoords="offset points")
    if len(counts) <= 12:
        ax.set_xticks(sorted(set(sizes)))
    else:
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.set(xlabel="Number of features", ylabel=score_label, title="Pareto front")
    ax.margins(x=0.12, y=0.15)
    ax.set_axisbelow(True)
    ax.grid(axis="y", alpha=0.2)
    ax.legend(frameon=False)
    return ax


def plot_set(front, best, ax, feature_names):
    columns = sorted({i for subset in front for i in subset.indices})
    position = {feature: j for j, feature in enumerate(columns)}
    membership = np.zeros((len(front), len(columns)), dtype=bool)
    for row, subset in enumerate(front):
        membership[row, [position[i] for i in subset.indices]] = True
    if ax is None:
        ax = _new_axes(
            (min(12, max(6, 0.55 * len(columns))), min(9, max(3, 1.5 + 0.43 * len(front))))
        )
    ax.imshow(
        membership,
        cmap=ListedColormap(["#edf2f2", _TEAL]),
        vmin=0,
        vmax=1,
        aspect="auto",
        interpolation="nearest",
        origin="upper",
    )

    # Keep the full matrix visible and thin tick labels on large sets.
    ticks = np.linspace(0, len(columns) - 1, min(len(columns), 18), dtype=int)
    labels = [
        str(columns[j] if feature_names is None else feature_names[columns[j]]) for j in ticks
    ]
    rotate = len(ticks) > 8 or any(len(label) > 7 for label in labels)
    ax.set_xticks(ticks, labels, rotation=45 if rotate else 0, ha="right" if rotate else "center")
    best_row = front.index(best)
    rows = np.union1d(np.linspace(0, len(front) - 1, min(len(front), 14), dtype=int), best_row)
    row_labels = [
        f"{i + 1}  ({front[i].score:.4g})" + ("  selected" if i == best_row else "") for i in rows
    ]
    ax.set_yticks(rows, row_labels)
    if max(membership.shape) <= 40:
        ax.set_xticks(np.arange(0.5, len(columns) - 0.5), minor=True)
        ax.set_yticks(np.arange(0.5, len(front) - 0.5), minor=True)
        ax.tick_params(which="minor", length=0)
        ax.grid(which="minor", color="white", linewidth=0.8)
    for i, label in zip(rows, ax.get_yticklabels()):
        if i == best_row:
            label.set_color(_ORANGE)
            label.set_fontweight("bold")
    ax.set(xlabel="Feature", ylabel="Subset (validation score)", title="Pareto set")
    ax.legend(
        handles=[Patch(facecolor=_TEAL, label="Included")],
        loc="lower right",
        bbox_to_anchor=(1, 1),
        frameon=False,
    )
    return ax
