"""What a part has to keep to so that its drawing can be read, and says one thing only."""

from __future__ import annotations

import itertools

import numpy as np
from part import Part, across
from pysat.solvers import Cadical153

GAP = 1.6  # parallel lines are at least so many millimetres apart


def faults(p: Part, gap: float = GAP) -> list:
    out = []
    # round features: whole circles in full material, and no two that meet
    for c in p.cyls:
        t = np.linspace(0, 2 * np.pi, 48, endpoint=False)
        w = np.r_[c.lo + 0.02, np.linspace(c.lo, c.hi, 14)[1:-1], c.hi - 0.02]
        a, b = across(c.axis)
        pts = np.zeros((len(t) * len(w), 3))
        pts[:, a], pts[:, b] = (
            np.tile(c.at[0] + (c.r + 1.0) * np.cos(t), len(w)),
            np.tile(c.at[1] + (c.r + 1.0) * np.sin(t), len(w)),
        )
        pts[:, c.axis] = np.repeat(w, len(t))
        full = p.inside(pts)
        if c.boss and full.any():
            out.append(f"boss at {c.at} is not free")
        if not c.boss and not full.all():
            out.append(f"hole {c} leaves the material")
    for c, d in itertools.combinations(p.cyls, 2):
        if c.axis == d.axis:
            far = np.hypot(c.at[0] - d.at[0], c.at[1] - d.at[1])
            along = min(c.hi, d.hi) - max(c.lo, d.lo)
            if 0 < far < c.r + d.r + 1 and along > -1:
                out.append(f"{c} and {d} meet")
            if far == 0 and along > -0.01 and c.r == d.r:
                out.append(f"{c} and {d} are one")
            if far == 0 and along > 0 and c.boss == d.boss:
                out.append(f"{c} and {d} overlap")
        else:
            box = []
            for q in (c, d):
                lo, hi = [0.0] * 3, [0.0] * 3
                for i, k in enumerate(across(q.axis)):
                    lo[k], hi[k] = q.at[i] - q.r, q.at[i] + q.r
                lo[q.axis], hi[q.axis] = q.lo, q.hi
                box.append((lo, hi))
            if all(min(box[0][1][k], box[1][1][k]) - max(box[0][0][k], box[1][0][k]) > -1.0 for k in range(3)):
                out.append(f"{c} and {d} meet")
    # lines side by side
    for k in range(3):
        at = {("plane", v) for v in p.planes(k)}
        centres = set()
        for c in p.cyls:
            if c.axis != k:
                m = c.at[across(c.axis).index(k)]
                at |= {("round", m - c.r), ("round", m + c.r)}
                centres.add(m)
        v = sorted(at, key=lambda q: q[1])
        for (ka, a), (kb, b) in itertools.pairwise(v):
            if b - a < gap and not (abs(b - a) < 1e-6 and ka == kb):
                out.append(f"lines at {'xyz'[k]} = {a:g} and {b:g}")
        for m in centres:
            for _, a in v:
                if abs(a - m) < gap:
                    out.append(f"centre at {'xyz'[k]} = {m:g} beside a line at {a:g}")
        for a, b in itertools.pairwise(sorted(centres)):
            if b - a < gap:
                out.append(f"centres at {'xyz'[k]} = {a:g} and {b:g}")
    # the depth of a round feature is where both side views show its outline
    for c in p.cyls:
        a, b = across(c.axis)
        spans = []
        for i in (0, 1):
            k, one = across(c.axis)[i], []
            for d in p.cyls:
                if d.axis == c.axis and d.r == c.r and d.at[i] == c.at[i]:
                    one.append((d.lo, d.hi))
            spans.append(one)
            del k
        inner = [(max(x[0], y[0]), min(x[1], y[1])) for x in spans[0] for y in spans[1] if min(x[1], y[1]) > max(x[0], y[0])]
        own = {(d.lo, d.hi) for d in p.cyls if d.axis == c.axis and d.r == c.r and d.at == c.at}
        if not all(any(lo >= o[0] and hi <= o[1] for o in own) for lo, hi in inner):
            out.append(f"the depth of {c} is not clear")
    for t in p.rounds:
        a, b = across(t.axis)
        q, _, _ = p.bend(t.axis, t.at)
        for k, v, s in ((a, t.at[0], q in (0, 2)), (b, t.at[1], q in (0, 1))):
            near = [w for w in p.planes(k) if (w < v if s else w > v)]
            if near and min(abs(w - v) for w in near) < t.r + 0.99 and min(abs(w - v) for w in near) != t.r:
                out.append(f"round corner at {t.at} reaches the next plane")
    return out


# ---- are there other parts with the same three views?


def columns(full: np.ndarray, view: str) -> tuple:
    """Cells seen along a view: an array [right, up, away from the eye], and the planes that it runs along."""
    from draft import ORIENT

    a, sa, b, sb = ORIENT[view]
    d = 3 - a - b
    f = np.transpose(full, (a, b, d))
    f = f[::sa, ::sb]
    toward = {"front": 1, "top": 1, "right": 1, "bottom": -1, "left": -1}[view]
    return f[:, :, ::-1] if toward > 0 else f


def line_kind(a, b) -> str:
    """The line between two columns of cells, both from the eye into the depth."""
    if (a == b).all():
        return "none"
    first = lambda c: int(np.argmax(c)) if c.any() else len(c)  # noqa: E731
    return "visible" if first(a) != first(b) else "hidden"


def others(p: Part, views: list, limit: int = 2) -> int:
    """How many arrangements of full and empty cells give the lines of these views (round things aside), up to a limit."""
    _, full = p.cells()
    ids = np.arange(1, full.size + 1).reshape(full.shape)
    top = [int(full.size)]
    s = Cadical153()

    def new():
        top[0] += 1
        return top[0]

    for view in views:
        f, v = columns(full, view), columns(ids, view)
        n = f.shape[2]
        prefix = {}

        def pre(i, j):
            """Variables: is something full in the first k+1 cells of a column?"""
            if (i, j) not in prefix:  # noqa: B023
                out = []
                for k in range(n):  # noqa: B023
                    x, c = new(), int(v[i, j, k])  # noqa: B023
                    s.add_clause([-c, x])
                    if out:
                        s.add_clause([-out[-1], x]), s.add_clause([-x, c, out[-1]])
                    else:
                        s.add_clause([-x, c])
                    out.append(x)
                prefix[i, j] = out  # noqa: B023
            return prefix[i, j]  # noqa: B023

        def differ(x, y):
            """At least one pair is different."""
            some = []
            for a, b in zip(x, y):
                d = new()
                s.add_clause([-d, a, b]), s.add_clause([-d, -a, -b])
                some.append(d)
            s.add_clause(some)

        empty = np.zeros(n, bool)
        for i in range(f.shape[0] + 1):
            for j in range(f.shape[1] + 1):
                for di, dj in ((1, 0), (0, 1)):
                    # the edge between the columns (i-di, j-dj) and (i, j)
                    p0, p1 = (i - di, j - dj), (i, j)
                    ok = [0 <= q[0] < f.shape[0] and 0 <= q[1] < f.shape[1] for q in (p0, p1)]
                    if not any(ok):
                        continue
                    kind = line_kind(*(f[q] if o else empty for q, o in zip((p0, p1), ok)))
                    if not all(ok):
                        q = p0 if ok[0] else p1
                        c = [int(x) for x in v[q]]
                        if kind == "none":
                            for x in c:
                                s.add_clause([-x])
                        else:
                            s.add_clause(c)
                        continue
                    x, y = [int(q) for q in v[p0]], [int(q) for q in v[p1]]
                    if kind == "none":
                        for a, b in zip(x, y):
                            s.add_clause([-a, b]), s.add_clause([a, -b])
                    elif kind == "hidden":
                        for a, b in zip(pre(*p0), pre(*p1)):
                            s.add_clause([-a, b]), s.add_clause([a, -b])
                        differ(x, y)
                    else:
                        differ(pre(*p0), pre(*p1))
    count = 0
    while count < limit and s.solve():
        m = set(s.get_model())
        cells = [int(c) for c in ids.ravel()]
        s.add_clause([-c if c in m else c for c in cells])
        count += 1
    s.delete()
    return count
