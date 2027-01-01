"""A machined part: boxes added and cut, corners rounded or taken off, round holes and bosses. All of it along the three axes.

x points to the right, y up, z towards whoever looks at the front view. The part lies in the corner of the axes.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field, replace

import numpy as np

AXES = "xyz"


@dataclass(frozen=True)
class Box:
    lo: tuple
    hi: tuple
    add: bool = True


@dataclass(frozen=True)
class Round:
    """The corner at (a, b) of the outline seen along `axis` is a quarter of a circle, wherever there is a corner."""

    axis: int
    at: tuple
    r: float


@dataclass(frozen=True)
class Slope:
    """The corner at (a, b) is cut off, `legs` away from it along the two other axes."""

    axis: int
    at: tuple
    legs: tuple


@dataclass(frozen=True)
class Cyl:
    axis: int
    at: tuple
    r: float
    lo: float
    hi: float
    boss: bool = False


def across(axis: int) -> tuple:
    """The two axes that are not `axis`, in their usual order."""
    return tuple(k for k in range(3) if k != axis)


@dataclass
class Part:
    name: str
    title: str
    boxes: list = field(default_factory=list)
    rounds: list = field(default_factory=list)
    slopes: list = field(default_factory=list)
    cyls: list = field(default_factory=list)

    # ---- the planes of the part and the cells between them

    def planes(self, axis: int, cyls: bool = True) -> list:
        s = {v for b in self.boxes for v in (b.lo[axis], b.hi[axis])}
        for t in self.slopes:
            if axis != t.axis:
                i = across(t.axis).index(axis)
                s |= {t.at[i] - self._way(t)[i] * t.legs[i]}
        if cyls:
            for c in self.cyls:
                if c.axis == axis:
                    s |= {c.lo, c.hi}
        return sorted(v for v in s if 0 <= v <= self.size()[axis])

    def size(self) -> tuple:
        c = [(b.hi) for b in self.boxes if b.add] + [
            tuple(x.hi if k == x.axis else 0 for k in range(3)) for x in self.cyls if x.boss
        ]
        return tuple(max(p[k] for p in c) for k in range(3))

    def cells(self) -> tuple:
        """The planes along the axes and for every cell between them whether it is full, corners still sharp, no holes."""
        p = [self.planes(k) for k in range(3)]
        mid = [np.array([(a + b) / 2 for a, b in itertools.pairwise(v)]) for v in p]
        full = np.zeros([len(m) for m in mid], bool)
        for b in self.boxes:
            inside = [(m > b.lo[k]) & (m < b.hi[k]) for k, m in enumerate(mid)]
            full[np.ix_(*inside)] = b.add
        return p, full

    def corner(self, axis: int, at: tuple) -> list:
        """For every layer along `axis` the four quadrants around a corner: (--, +-, -+, ++)."""
        p, full = self.cells()
        a, b = across(axis)
        f = np.moveaxis(full, axis, 2)
        ia, ib = p[a].index(at[0]), p[b].index(at[1])
        get = lambda i, j, k: bool(0 <= i < f.shape[0] and 0 <= j < f.shape[1] and f[i, j, k])  # noqa: E731
        return [(get(ia - 1, ib - 1, k), get(ia, ib - 1, k), get(ia - 1, ib, k), get(ia, ib, k)) for k in range(f.shape[2])]

    def bend(self, axis: int, at: tuple) -> tuple:
        """Which quadrant differs from the other three at a corner, the layers where that is so, and whether it is the full one."""
        layers, found = [], set()
        for k, q in enumerate(self.corner(axis, at)):
            if sum(q) in (1, 3):
                found.add((q.index(sum(q) == 1), sum(q) == 1))
                layers.append(k)
            elif sum(q) == 2:
                raise ValueError(f"{self.name}: an edge runs through the corner {at} along {AXES[axis]}")
        if len(found) != 1:
            raise ValueError(f"{self.name}: {found or 'no'} corner at {at} along {AXES[axis]}")
        ((quadrant, convex),) = found
        return quadrant, convex, layers

    def _way(self, t) -> tuple:
        """Signs from the odd quadrant to the corner, along the two axes across."""
        q = self.__dict__.setdefault("_ways", {}).get((t.axis, t.at))
        if q is None:
            q = self._quadrant_of_boxes(t)
            self._ways[t.axis, t.at] = q
        return (1 if q in (0, 2) else -1), (1 if q in (0, 1) else -1)

    def _quadrant_of_boxes(self, t) -> int:
        bare = replace(self, slopes=[], rounds=[], cyls=[])
        bare.__dict__.pop("_ways", None)
        return bare.bend(t.axis, t.at)[0]

    # ---- is a point inside?

    def inside(self, pts: np.ndarray) -> np.ndarray:
        """Full or empty for points, straight from the features. The answers come from the CAD kernel, this one checks it."""
        pts = np.asarray(pts, float)
        r = np.zeros(len(pts), bool)
        for b in self.boxes:
            m = np.all((pts > b.lo) & (pts < b.hi), axis=1)
            r[m] = b.add
        p, _ = self.cells()
        for t in [*self.rounds, *self.slopes]:
            quadrant, convex, layers = self.bend(t.axis, t.at)
            a, b = across(t.axis)
            sa, sb = (1 if quadrant in (0, 2) else -1), (1 if quadrant in (0, 1) else -1)
            u, v = (t.at[0] - pts[:, a]) * sa, (t.at[1] - pts[:, b]) * sb  # both from 0 at the corner into the odd quadrant
            if isinstance(t, Round):
                m = (u > 0) & (v > 0) & (u < t.r) & (v < t.r) & ((t.r - u) ** 2 + (t.r - v) ** 2 > t.r**2)
            else:
                m = (u > 0) & (v > 0) & (u / t.legs[0] + v / t.legs[1] < 1)
            w = pts[:, t.axis]
            m &= np.any([(w > p[t.axis][k]) & (w < p[t.axis][k + 1]) for k in layers], axis=0)
            r[m] = not convex
        for c in sorted(self.cyls, key=lambda c: not c.boss):
            a, b = across(c.axis)
            m = (pts[:, a] - c.at[0]) ** 2 + (pts[:, b] - c.at[1]) ** 2 < c.r**2
            m &= (pts[:, c.axis] > c.lo) & (pts[:, c.axis] < c.hi)
            r[m] = c.boss
        return r

    # ---- the same part with other numbers

    def moved(self, maps: list, radius) -> Part:
        """`maps`: for every axis a dictionary from the old to the new positions. `radius`: a function of a feature."""
        m = lambda p: tuple(maps[k][v] for k, v in enumerate(p))  # noqa: E731
        two = lambda axis, p: tuple(maps[k][v] for k, v in zip(across(axis), p))  # noqa: E731
        slopes = []
        for t in self.slopes:
            way = self._way(t)
            new = two(t.axis, t.at)
            far = two(t.axis, tuple(p - w * leg for p, w, leg in zip(t.at, way, t.legs)))
            slopes.append(Slope(t.axis, new, tuple(abs(p - q) for p, q in zip(new, far))))
        return Part(
            self.name,
            self.title,
            [Box(m(b.lo), m(b.hi), b.add) for b in self.boxes],
            [Round(t.axis, two(t.axis, t.at), radius(t)) for t in self.rounds],
            slopes,
            [Cyl(c.axis, two(c.axis, c.at), radius(c), maps[c.axis][c.lo], maps[c.axis][c.hi], c.boss) for c in self.cyls],
        )

    def positions(self, axis: int) -> list:
        """Everything along an axis that a dimension can go to: planes and the centres of cylinders."""
        s = set(self.planes(axis))
        for c in self.cyls:
            if c.axis != axis:
                s.add(c.at[across(c.axis).index(axis)])
        for b in self.boxes:
            s |= {b.lo[axis], b.hi[axis]}
        return sorted(s)
