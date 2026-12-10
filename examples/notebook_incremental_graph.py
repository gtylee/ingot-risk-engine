"""Plot the two-projection teaching graph in notebook 20.

All displayed edges and active nodes are supplied by the notebook's checked
market and pricing records. This module does not run valuations.
"""
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Patch
import numpy as np


def draw_incremental_graph(*, edges, labels, positions, changed, shared_curve,
                           reuse_color, compute_color, ink_color):
    """Return the portrait figure for the checked two-projection example."""
    # Portrait layout is readable on a phone. The common vertical spine
    # groups the four real outgoing discount-curve dependencies.
    graph_fig, graph_ax = plt.subplots(figsize=(5.9, 7.6))
    graph_ax.set(xlim=(0, 7), ylim=(0.6, 9.7))
    graph_ax.axis("off")
    width, height = 2.8, 0.94

    def boundary(start, end):
        # Attach an arrow to the rectangle boundary.
        delta = np.asarray(end, dtype=float) - np.asarray(start, dtype=float)
        fractions = [
            half / abs(component)
            for half, component in zip((width/2, height/2), delta, strict=True)
            if component != 0.
        ]
        return np.asarray(start, dtype=float) + min(fractions) * delta

    def draw_arrow(start, end, *, active=False):
        graph_ax.add_patch(FancyArrowPatch(
            start, end,
            arrowstyle="-|>", mutation_scale=13,
            color=compute_color if active else "#68818A",
            linewidth=2.4 if active else 1.4,
            shrinkA=2, shrinkB=2, zorder=1,
        ))

    shared_dependents = [
        second for first, second in edges if first == shared_curve
    ]
    assert len(shared_dependents) == 4
    spine_x, spine_top = positions[shared_curve]
    spine_bottom = min(positions[key][1] for key in shared_dependents)
    graph_ax.plot(
        (spine_x, spine_x), (spine_top-height/2, spine_bottom),
        color="#68818A", linewidth=1.4, zorder=1,
    )
    for key in shared_dependents:
        x, y = positions[key]
        draw_arrow((spine_x, y), (x + width/2 if x < spine_x else x-width/2, y))

    for first, second in edges:
        if first == shared_curve:
            continue
        a, b = positions[first], positions[second]
        draw_arrow(
            boundary(a, b), boundary(b, a),
            active=first in changed and second in changed,
        )

    for key, (x, y) in positions.items():
        color = compute_color if key in changed else reuse_color
        graph_ax.add_patch(FancyBboxPatch(
            (x-width/2, y-height/2), width, height,
            boxstyle="round,pad=0.04,rounding_size=0.10",
            facecolor=color, edgecolor="none", zorder=2,
        ))
        graph_ax.text(
            x, y, labels[key], ha="center", va="center",
            fontsize=12, color=ink_color if key in changed else "white",
            weight="bold", zorder=3,
        )

    graph_ax.set_title(
        "One quote changes only its\nown dependency branch",
        loc="left", fontsize=17, weight="bold", color=ink_color, pad=12,
    )
    graph_ax.legend(
        handles=[
            Patch(color=compute_color, label="Changed / recomputed"),
            Patch(color=reuse_color, label="Unchanged / reused"),
        ],
        loc="lower center", bbox_to_anchor=(0.5, -0.025),
        ncol=1, frameon=False, fontsize=11,
    )
    graph_fig.tight_layout()
    return graph_fig
