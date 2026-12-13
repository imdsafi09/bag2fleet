"""A picture of the plan: who drives where, and where they meet."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.legend_handler import HandlerLine2D  # noqa: E402

COLORS = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647")
INK, SOFT, GRID = "#191919", "#666666", "#e6e6e6"


def _neutral(shown, original):
    shown.update_from(original)
    shown.set_color(SOFT)
    shown.set_markeredgecolor("white")


def draw(plan, route, names, path):
    """One small map per robot, so any number of robots stays readable."""
    n = len(names)
    columns = min(n, 3 if n != 4 else 2)
    rows = -(-n // columns)
    low, high = route.p[:, :2].min(axis=0), route.p[:, :2].max(axis=0)
    wide, tall = np.maximum(high - low, 0.15 * (high - low).max())
    panel = np.clip(4.2 * tall / wide, 2.2, 5.5)
    figure, axes = plt.subplots(rows, columns, figsize=(4.2 * columns, panel * rows + 0.9),
                                squeeze=False, sharex=True, sharey=True, layout="constrained")
    figure.suptitle(f"One recording, {n} robots", color=INK, fontsize=13, x=0.02, ha="left")
    for k, axis in enumerate(axes.flat):
        axis.set_aspect("equal")
        axis.grid(color=GRID, linewidth=0.6)
        axis.set_axisbelow(True)
        axis.tick_params(colors=SOFT, labelsize=8, length=0)
        for spine in axis.spines.values():
            spine.set_visible(False)
        if k >= n:
            axis.set_visible(False)
            continue
        begin, stop = plan.segments[k]
        inside = (route.t >= begin) & (route.t < stop)
        axis.plot(route.p[:, 0], route.p[:, 1], color="#cfcfcf", linewidth=1.2, zorder=1,
                  label="full route")
        own = route.p[inside]
        axis.plot(own[:, 0], own[:, 1], color=COLORS[k % len(COLORS)], linewidth=2.4, zorder=2,
                  label="this robot")
        axis.plot(*own[0, :2], "o", color=COLORS[k % len(COLORS)], markersize=9, zorder=4,
                  markeredgecolor="white", markeredgewidth=2, label="start")
        where = [route.p[np.searchsorted(route.t, m.t_a if m.a == k else m.t_b)]
                 for m in plan.meetings if k in (m.a, m.b)]
        if where:
            where = np.array(where)
            axis.plot(where[:, 0], where[:, 1], "x", color=INK, markersize=6, zorder=3,
                      markeredgewidth=1.4, label="meets another robot")
        minutes = (stop - begin) / 6e10
        length = np.linalg.norm(np.diff(own, axis=0), axis=1).sum()
        axis.set_title(f"{names[k]}   {minutes:.1f} min, {length:.0f} m", color=INK, fontsize=10,
                       loc="left")
    for axis in axes[:, 0]:
        axis.set_ylabel("y (m)", color=SOFT, fontsize=8)
    for axis in axes[-1]:
        axis.set_xlabel("x (m)", color=SOFT, fontsize=8)
    found = {}
    for axis in axes.flat[:n]:
        found.update({label: h for h, label in zip(*axis.get_legend_handles_labels())})
    # Each panel has its own colour, so the legend uses a neutral one.
    neutral = {h: HandlerLine2D(update_func=_neutral) for label, h in found.items()
               if label in ("this robot", "start")}
    figure.legend(found.values(), found.keys(), loc="outside lower left", ncols=4, frameon=False,
                  fontsize=8, labelcolor=SOFT, handler_map=neutral)
    figure.savefig(path, dpi=130, facecolor="white")
    plt.close(figure)