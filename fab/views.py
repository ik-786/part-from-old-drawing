"""From the edges that the CAD kernel draws, most of them several times, to the lines on paper."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

EPS = 1e-4


@dataclass(frozen=True)
class Seg:
    kind: str  # visible or hidden
    a: tuple
    b: tuple


@dataclass(frozen=True)
class Arc:
    kind: str
    c: tuple
    r: float
    lo: float  # degrees, counterclockwise from lo to hi
    hi: float


def _union(spans: list) -> list:
    out = []
    for lo, hi in sorted(spans):
        if out and lo <= out[-1][1] + EPS:
            out[-1][1] = max(out[-1][1], hi)
        else:
            out.append([lo, hi])
    return out


def _minus(spans: list, cut: list) -> list:
    out = []
    for lo, hi in spans:
        for a, b in cut:
            if b <= lo or a >= hi:
                continue
            if a > lo + EPS:
                out.append([lo, a])
            lo = max(lo, b)
        if hi > lo + EPS:
            out.append([lo, hi])
    return out


def _circle(p: np.ndarray):
    """Centre and radius of a circle through points, or None."""
    a = np.c_[2 * p, np.ones(len(p))]
    s, *_ = np.linalg.lstsq(a, (p**2).sum(axis=1), rcond=None)
    r = float(np.sqrt(max(s[2] + s[0] ** 2 + s[1] ** 2, 0)))
    return (float(s[0]), float(s[1]), r) if np.abs(np.hypot(*(p - s[:2]).T) - r).max() < 1e-3 else None


def clean(edges: list) -> list:
    """Every line once; where a visible and a hidden edge fall together, the visible one is drawn. Smooth edges are not drawn."""
    straight, round_ = {}, {}
    ends = np.array([q for _, p in edges for q in (p[0], p[-1])])

    def snap(q):
        k = int(np.abs(ends - q).sum(axis=1).argmin())
        q = ends[k] if np.abs(ends[k] - q).max() < 0.03 else q
        return tuple(float(round(v, 3)) + 0.0 for v in q)

    for kind, p in edges:
        if kind.startswith("smooth"):
            continue
        a, b = p[0], p[-1]
        d = b - a
        n = float(np.hypot(*d))
        # straight? all points on the line from the first to the last
        off = np.abs((p - a) @ np.array([-d[1], d[0]]) / n).max() if n > EPS else np.abs(p - a).max()
        if off < 1e-4:
            if n < 1e-3:
                continue
            e = d / n
            if e[0] < -1e-6 or (abs(e[0]) <= 1e-6 and e[1] < 0):
                e = -e
            key = (round(float(e[0]), 3) + 0.0, round(float(e[1]), 3) + 0.0, round(float(a @ (-e[1], e[0])), 3) + 0.0)
            straight.setdefault(key, {}).setdefault(kind, []).append((float((p @ e).min()), float((p @ e).max())))
        else:
            c = _circle(p)
            if c is None:
                raise ValueError("a curve that is not a circle")
            w = np.degrees(np.unwrap(np.arctan2(p[:, 1] - c[1], p[:, 0] - c[0])))
            lo, hi = float(w.min()), float(w.max())
            turn = np.floor(lo / 360 + 1e-9) * 360
            lo, hi = lo - turn, hi - turn
            spans = round_.setdefault(tuple(round(v, 3) + 0.0 for v in c), {}).setdefault(kind, [])
            spans += [(lo, hi)] if hi <= 360 + EPS else [(lo, 360.0), (0.0, hi - 360)]
    out = []
    for (ex, ey, off), kinds in straight.items():
        e, n = np.array([ex, ey]), np.array([-ey, ex])
        vis = _union(kinds.get("visible", []))
        for kind, spans in (("visible", vis), ("hidden", _minus(_union(kinds.get("hidden", [])), vis))):
            for lo, hi in spans:
                a, b = e * lo + n * off, e * hi + n * off
                out.append(Seg(kind, snap(a), snap(b)))
    for (x, y, r), kinds in round_.items():
        vis = _union(kinds.get("visible", []))
        for kind, spans in (("visible", vis), ("hidden", _minus(_union(kinds.get("hidden", [])), vis))):
            for lo, hi in spans:
                out.append(Arc(kind, (float(x), float(y)), float(r), round(float(lo), 3), round(float(hi), 3)))
    return out
