"""Choose where to cut the route so that the robots really do meet."""

from dataclasses import dataclass
from itertools import combinations
from math import comb

import numpy as np

from . import Bag2FleetError
from .geometry import yaw_of

MAX_ROBOTS = 10


@dataclass
class Route:
    """Where the robot was. `t` is the bag's clock, `stamp` the messages' own clock (ns)."""

    t: np.ndarray
    stamp: np.ndarray
    p: np.ndarray
    q: np.ndarray
    source: str
    frame: str


@dataclass
class Meeting:
    """Two robots at the same place. Times are on the bag's original clock (ns)."""

    a: int
    b: int
    t_a: int
    t_b: int
    distance: float
    heading_deg: float
    shared_m: float


@dataclass
class Plan:
    """segments[i] = (start, stop) in original bag time; stop is exclusive."""

    segments: list
    shared_m: np.ndarray
    meetings: list
    groups: list

    @property
    def connected(self):
        return len(self.groups) == 1


class Thinned:
    """The route as points a fixed distance apart, so standing still does not count."""

    def __init__(self, route, radius):
        step = radius / 3
        keep = [0]
        last = route.p[0]
        for i in range(1, len(route.p)):
            if np.linalg.norm(route.p[i] - last) >= step:
                keep.append(i)
                last = route.p[i]
        keep = np.array(keep)
        self.t = route.t[keep]
        self.p = route.p[keep]
        self.yaw = yaw_of(route.q[keep])
        hop = np.linalg.norm(np.diff(self.p, axis=0), axis=1)
        self.s = np.concatenate([[0.0], np.cumsum(hop)])
        self.length = np.concatenate([hop, [0.0]])
        self.radius = radius
        # Two points only count as a revisit if the robot drove away in between.
        # Otherwise the end of one piece would always "meet" the start of the next.
        self.away = 4 * radius

    def near(self, lo, hi, lo2, hi2):
        """Distances between two index ranges; inf where it is not a revisit."""
        d = np.linalg.norm(self.p[lo:hi, None] - self.p[None, lo2:hi2], axis=2)
        gap = np.abs(self.s[lo:hi, None] - self.s[None, lo2:hi2])
        return np.where((d <= self.radius) & (gap > self.away), d, np.inf)


def _groups(shared, minimum):
    n = len(shared)
    left, groups = set(range(n)), []
    while left:
        todo, group = [left.pop()], []
        while todo:
            i = todo.pop()
            group.append(i)
            linked = [j for j in left if shared[i, j] > minimum]
            left.difference_update(linked)
            todo.extend(linked)
        groups.append(sorted(group))
    return sorted(groups)


def _weakest_link(shared):
    """Widest-path spanning tree: the weakest link the whole team depends on."""
    n = len(shared)
    inside, weakest = {0}, np.inf
    while len(inside) < n:
        best, who = max((shared[i, j], j) for i in inside for j in range(n) if j not in inside)
        inside.add(who)
        weakest = min(weakest, best)
    return weakest


def _bins_for(n):
    bins = 60
    while bins > 2 * n and comb(bins - 1, n - 1) > 40000:
        bins -= 1
    return bins


def _meeting_table(points, edges):
    """table[b, j0, j1]: metres driven in bins before b that revisit bins j0..j1-1."""
    nb = len(edges) - 1
    m = len(points.p)
    which = np.clip(np.searchsorted(edges, points.t, side="right") - 1, 0, nb - 1)
    has = np.zeros((m, nb), bool)
    starts = np.searchsorted(which, np.arange(nb + 1))
    for lo in range(0, m, 512):
        hi = min(lo + 512, m)
        close = np.isfinite(points.near(lo, hi, 0, m))
        for b in range(nb):
            if starts[b] < starts[b + 1]:
                has[lo:hi, b] = close[:, starts[b]:starts[b + 1]].any(axis=1)
    seen = np.concatenate([np.zeros((m, 1), int), np.cumsum(has, axis=1)], axis=1)
    table = np.zeros((nb + 1, nb + 1, nb + 1))
    for j0 in range(nb):
        for j1 in range(j0 + 1, nb + 1):
            hit = seen[:, j1] > seen[:, j0]
            table[1:, j0, j1] = np.cumsum(
                np.bincount(which, weights=points.length * hit, minlength=nb))
    return table


def choose_cuts(route, n, radius, t0, t1):
    """Cut times (ns) giving every robot a fair share and the team the strongest link."""
    points = Thinned(route, radius)
    nb = _bins_for(n)
    edges = np.linspace(t0, t1, nb + 1)
    table = _meeting_table(points, edges)
    fair = nb / n
    target = max(0.15 * points.s[-1] / n, 1e-9)
    best, best_score = None, -np.inf
    for inner in combinations(range(1, nb), n - 1):
        cut = (0, *inner, nb)
        shortest = min(b - a for a, b in zip(cut, cut[1:]))
        if shortest < 0.5 * fair:
            continue
        shared = np.zeros((n, n))
        for i in range(n):
            for j in range(i + 1, n):
                ij = table[cut[i + 1], cut[j], cut[j + 1]] - table[cut[i], cut[j], cut[j + 1]]
                ji = table[cut[j + 1], cut[i], cut[i + 1]] - table[cut[j], cut[i], cut[i + 1]]
                shared[i, j] = shared[j, i] = min(ij, ji)
        score = 0.5 * shortest / fair - 10 * (len(_groups(shared, 0)) - 1)
        score += min(_weakest_link(shared) / target, 1) ** 0.5
        if score > best_score:
            best, best_score = cut, score
    return [int(edges[i]) for i in best[1:-1]]


def _pair(points, a, b, seg_a, seg_b):
    """Metres of shared route, and one Meeting per separate encounter."""
    ia = np.flatnonzero((points.t >= seg_a[0]) & (points.t < seg_a[1]))
    ib = np.flatnonzero((points.t >= seg_b[0]) & (points.t < seg_b[1]))
    if not len(ia) or not len(ib):
        return 0.0, []
    best_d = np.full(len(ia), np.inf)
    best_j = np.zeros(len(ia), int)
    back = np.zeros(len(ib), bool)
    for k in range(0, len(ia), 512):
        d = points.near(ia[k], ia[min(k + 512, len(ia)) - 1] + 1, ib[0], ib[-1] + 1)
        best_d[k:k + 512] = d.min(axis=1)
        best_j[k:k + 512] = d.argmin(axis=1)
        back |= np.isfinite(d).any(axis=0)
    hits = np.flatnonzero(np.isfinite(best_d))
    if not len(hits):
        return 0.0, []
    meetings = []
    # A break of a few points along either robot's route starts a new encounter.
    breaks = np.flatnonzero((np.diff(hits) > 4) | (np.abs(np.diff(best_j[hits])) > 12)) + 1
    for group in np.split(hits, breaks):
        k = group[np.argmin(best_d[group])]
        i, j = ia[k], ib[best_j[k]]
        turn = abs((points.yaw[i] - points.yaw[j] + np.pi) % (2 * np.pi) - np.pi)
        meetings.append(Meeting(a, b, int(points.t[i]), int(points.t[j]), float(best_d[k]),
                                float(np.degrees(turn)), float(points.length[ia[group]].sum())))
    shared = min(points.length[ia[hits]].sum(), points.length[ib[back]].sum())
    return float(shared), meetings


def make_plan(route, n, *, radius=3.0, t0=None, t1=None, cuts=None, overlap=0.0):
    """Plan n robots over the bag's time span. cuts and overlap are in seconds."""
    t0 = int(route.t[0]) if t0 is None else int(t0)
    t1 = int(route.t[-1]) + 1 if t1 is None else int(t1)
    if not 2 <= n <= MAX_ROBOTS:
        raise Bag2FleetError(f"The number of robots must be 2 to {MAX_ROBOTS}, not {n}.")
    if radius <= 0:
        raise Bag2FleetError("The meeting distance must be more than 0 m.")
    if overlap < 0:
        raise Bag2FleetError("The overlap cannot be negative.")
    points = Thinned(route, radius)
    if len(points.p) < 3 * n:
        raise Bag2FleetError(
            f"The robot only travels {points.s[-1]:.1f} m in this bag, which is too short "
            f"to split {n} ways with a meeting distance of {radius:g} m.")
    if cuts is None:
        edges = choose_cuts(route, n, radius, t0, t1)
    else:
        edges = [t0 + round(c * 1e9) for c in cuts]
        if len(edges) != n - 1:
            raise Bag2FleetError(f"{n} robots need {n - 1} cut times, not {len(edges)}.")
        if sorted(set(edges)) != edges or edges[0] <= t0 or edges[-1] >= t1:
            raise Bag2FleetError(
                f"Cut times must increase and lie inside the bag (0 to {(t1 - t0) / 1e9:.1f} s).")
    edges = [t0, *edges, t1]
    early = round(overlap * 1e9)
    segments = [(max(t0, a - early) if i else a, b)
                for i, (a, b) in enumerate(zip(edges, edges[1:]))]
    for i, (a, b) in enumerate(segments):
        if np.count_nonzero((route.t >= a) & (route.t < b)) < 2:
            raise Bag2FleetError(f"Robot {i + 1} would have no position data. Use other cuts.")
    shared = np.zeros((n, n))
    meetings = []
    for i in range(n):
        for j in range(i + 1, n):
            shared[i, j], found = _pair(points, i, j, segments[i], segments[j])
            shared[j, i] = shared[i, j]
            meetings += found
    return Plan(segments, shared, meetings, _groups(shared, 0))