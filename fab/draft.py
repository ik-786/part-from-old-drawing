"""The drawing: three views on a sheet, dimensions, notes, a title block. Lines on paper in millimetres, y up.

The lines come from the part as it was once drawn, the numbers from the part as it is now.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field

import numpy as np
from lettering import Hand
from part import Part, across
from solid import lines, solid
from views import Arc, Seg, clean

SHEET = (420.0, 297.0)
FRAME = (20.0, 10.0, 410.0, 287.0)
BLOCK = (252.0, 10.0, 410.0, 50.0)  # the title block
FIRST, STEP = 10.0, 7.5  # from the view to the first dimension line, and from one to the next
# view: axis to the right and its direction, axis up and its direction
ORIENT = {"front": (0, 1, 1, 1), "top": (0, 1, 2, -1), "bottom": (0, 1, 2, 1), "right": (2, -1, 1, 1), "left": (2, 1, 1, 1)}


class NoRoom(Exception):
    pass


@dataclass
class Style:
    projection: str = "third"
    up: bool = True  # the second view is above the front view, else below
    right: bool = True  # the third view is to the right of it, else to the left
    arrow: str = "filled"  # filled, open, tick, dot
    text: str = "above"  # above the dimension line, or in a gap of it
    aligned: bool = True  # numbers of upright dimensions are turned by 90 degrees
    point: str = "."
    zeros: bool = False  # 40.0 for 40
    deep: str = "↧"  # or DEEP
    thick: float = 0.6
    thin: float = 0.22
    dash: tuple = (3.0, 1.1)
    height: float = 3.5
    chain: float = 0.5  # how much the draughtsman likes chains of dimensions
    shaky: float = 1.0
    strike: int = 0  # so many numbers are crossed out and written again
    fits: float = 0.0
    underline: bool = False  # numbers that do not agree with the lines are underlined
    company: str = "ALDER & PRYCE"


@dataclass
class Ink:
    kind: str  # visible hidden centre thin text fill
    pts: np.ndarray


@dataclass
class Dim:
    view: str
    upright: bool  # measures along the paper's y
    side: int  # +1: above or to the right of the view
    axis: int
    a: float
    b: float
    text: str = ""
    lane: int = 0
    old: str = ""
    off: bool = False


@dataclass
class Call:
    view: str
    text: str
    tip: tuple  # centre in the view and radius; radius 0: a point
    r: float
    arc: tuple | None = None


@dataclass
class Sheet:
    ink: list = field(default_factory=list)
    texts: list = field(default_factory=list)  # (text, box) for checks

    def line(self, kind: str, *pts) -> None:
        self.ink.append(Ink(kind, np.array(pts, float)))


def number(v: float, s: Style) -> str:
    t = f"{v:.2f}".rstrip("0").rstrip(".")
    if s.zeros and "." not in t:
        t += ".0"
    return t.replace(".", s.point)


class Drawing:
    def __init__(self, now: Part, drawn: Part, style: Style, rng: np.random.Generator, info: dict):
        self.now, self.drawn, self.s, self.rng, self.info = now, drawn, style, rng, info
        self.size = drawn.size()
        third = style.projection == "third"
        self.views = ["front", "top" if style.up == third else "bottom", "right" if style.right == third else "left"]
        body = solid(drawn)
        self.edges = {v: [self._shift(v, e) for e in clean(lines(body, v))] for v in self.views}
        self.true = [dict(zip(drawn.positions(k), now.positions(k))) for k in range(3)]
        for k in range(3):
            assert len(drawn.positions(k)) == len(now.positions(k))
        self.hand = Hand(rng, style.shaky)
        self.sheet = Sheet()

    # ---- a view

    def _shift(self, view: str, e):
        """Kernel coordinates to coordinates that start at 0."""
        a, sa, b, sb = ORIENT[view]
        d = (0.0 if sa > 0 else self.size[a], 0.0 if sb > 0 else self.size[b])
        m = lambda p: (round(p[0] + d[0], 3), round(p[1] + d[1], 3))  # noqa: E731
        return Seg(e.kind, m(e.a), m(e.b)) if isinstance(e, Seg) else Arc(e.kind, m(e.c), e.r, e.lo, e.hi)

    def uv(self, view: str, p) -> tuple:
        """A point of the part in a view."""
        a, sa, b, sb = ORIENT[view]
        return (p[a] if sa > 0 else self.size[a] - p[a], p[b] if sb > 0 else self.size[b] - p[b])

    def _pos(self, view: str, upright: bool, value: float) -> float:
        a, sa, b, sb = ORIENT[view]
        k, s = (b, sb) if upright else (a, sa)
        return value if s > 0 else self.size[k] - value

    def paper(self, view: str, q) -> np.ndarray:
        return self.at[view] + np.asarray(q, float) * self.scale

    def _centres(self, view: str) -> list:
        """Centre lines: ('cross', centre, radius) or ('axis', from, to)."""
        a, _, b, _ = ORIENT[view]
        out = {}
        for c in self.drawn.cyls:
            p, q = [0.0] * 3, [0.0] * 3
            for i, k in enumerate(across(c.axis)):
                p[k] = q[k] = c.at[i]
            p[c.axis], q[c.axis] = c.lo, c.hi
            if c.axis not in (a, b):
                key = ("cross", self.uv(view, p))
                out[key] = max(out.get(key, 0), c.r)
            else:
                u, v = sorted([self.uv(view, p), self.uv(view, q)])
                i = 0 if u[1] == v[1] else 1
                key = ("axis", i, u[1 - i])
                out.setdefault(key, []).append([u[i], v[i]])
        r = []
        for key, v in out.items():
            if key[0] == "cross":
                r.append(("cross", key[1], v))
            else:
                spans = []
                for lo, hi in sorted(v):
                    if spans and lo <= spans[-1][1] + 0.01:
                        spans[-1][1] = max(hi, spans[-1][1])
                    else:
                        spans.append([lo, hi])
                for lo, hi in spans:
                    e = [[0, 0], [0, 0]]
                    e[0][key[1]], e[1][key[1]], e[0][1 - key[1]], e[1][1 - key[1]] = lo, hi, key[2], key[2]
                    r.append(("axis", tuple(e[0]), tuple(e[1])))
        return r

    def anchor(self, view: str, upright: bool, value: float):
        """Everything drawn at a position, as (from, to) across, and whether some of it is visible. None: nothing there."""
        t = self._pos(view, upright, value)
        i = 1 if upright else 0
        lo, hi, good = [], [], False
        for e in self.edges[view]:
            if isinstance(e, Seg):
                on = [q for q in (e.a, e.b) if abs(q[i] - t) < 0.01]
                if len(on) == 2 or (on and abs(e.a[0] - e.b[0]) > 0.01 and abs(e.a[1] - e.b[1]) > 0.01):
                    lo.append(min(q[1 - i] for q in on))
                    hi.append(max(q[1 - i] for q in on))
                    good |= e.kind == "visible"
        over = 2.5 / self.scale
        for c in self._centres(view):
            if c[0] == "cross" and abs(c[1][i] - t) < 0.01:
                lo.append(c[1][1 - i] - c[2] - over)
                hi.append(c[1][1 - i] + c[2] + over)
                good = True
            elif c[0] == "axis" and abs(c[1][i] - t) < 0.01 and abs(c[2][i] - t) < 0.01:
                lo.append(min(c[1][1 - i], c[2][1 - i]) - over)
                hi.append(max(c[1][1 - i], c[2][1 - i]) + over)
        return (min(lo), max(hi), good) if lo else None

    # ---- which dimensions, and where

    def notes(self) -> list:
        """Sizes that are written at an arrow. Returns also the pairs of positions that they settle, for every axis."""
        s, d, n = self.s, self.drawn, self.now
        calls, settled = [], [[], [], []]
        along = {next(k for k in range(3) if k not in ORIENT[v][::2]): v for v in self.views}
        groups = {}
        for c, t in zip(d.cyls, n.cyls):
            groups.setdefault((c.axis, c.r), []).append((c, t))
        for (axis, r), members in groups.items():
            v = along[axis]
            alike = {(c.boss, c.lo, c.hi) for c, _ in members}
            boss, lo, hi = next(iter(alike))
            members = list({c.at: (c, t) for c, t in members}.values())  # every circle once
            t = members[0][1]
            text = "Ø" + number(2 * t.r, s)
            faces = d.planes(axis, cyls=False)  # a depth is only worth a note if nothing else has it
            blind = len(alike) == 1 and not boss and (lo in faces) != (hi in faces)
            if s.fits and not boss and self.rng.random() < s.fits and t.r >= 5:
                text += str(self.rng.choice(["H7", "H8"]))
            elif blind and (lo, hi) not in settled[axis] and self.rng.random() < 0.55:
                deep = number(t.hi - t.lo, s)
                text += f"↧{deep}" if s.deep == "↧" else f"×{deep} DEEP"
                settled[axis].append((lo, hi))
            if len(members) > 1:
                text = f"{len(members)}×" + text
            c = members[int(self.rng.integers(len(members)))][0]
            p = [0.0] * 3
            for i, k in enumerate(across(axis)):
                p[k] = c.at[i]
            calls.append(Call(v, text, self.uv(v, p), r))
        groups = {}
        for c, t in zip(d.rounds, n.rounds):
            groups.setdefault((c.axis, c.r), []).append((c, t))
        for (axis, r), members in groups.items():
            v = along[axis]
            text = ("" if len(members) == 1 else f"{len(members)}×") + "R" + number(members[0][1].r, s)
            for c, _ in self.rng.permutation(np.array(members, dtype=object)):
                p = [0.0] * 3
                for i, k in enumerate(across(axis)):
                    p[k] = c.at[i]
                corner = np.array(self.uv(v, p))
                arc = [
                    e
                    for e in self.edges[v]
                    if isinstance(e, Arc)
                    and abs(e.r - r) < 0.01
                    and e.hi - e.lo < 100
                    and np.abs(np.abs(np.array(e.c) - corner) - r).max() < 0.02
                ]
                if arc:
                    calls.append(Call(v, text, arc[0].c, r, (arc[0].lo, arc[0].hi)))
                    break
            else:
                raise ValueError(f"{d.name}: no arc for R{r}")
        groups = {}
        for c, t in zip(d.slopes, n.slopes):
            if abs(c.legs[0] - c.legs[1]) < 0.01 and abs(t.legs[0] - t.legs[1]) < 0.01 and t.legs[0] <= 6:
                groups.setdefault((c.axis, c.legs[0]), []).append((c, t))
        for (axis, _), members in groups.items():
            v = along[axis]
            text = ("" if len(members) == 1 else f"{len(members)}×") + "C" + number(members[0][1].legs[0], s)
            for i, (c, _) in enumerate(members):
                way = d._way(c)
                far = [round(a - w * k, 6) for a, w, k in zip(c.at, way, c.legs)]
                for k, x, y in zip(across(axis), c.at, far):
                    settled[k] += [q for q in [tuple(sorted((x, y)))] if q not in settled[k]]
                if i == 0:
                    p = [0.0] * 3
                    for k, x, y in zip(across(axis), c.at, far):
                        p[k] = (x + y) / 2
                    calls.append(Call(v, text, self.uv(v, p), 0.0))
        self.calls = calls
        return settled

    def plan(self) -> None:
        """A tree of dimensions along every axis, and views and sides for them."""
        rng, s = self.rng, self.s
        settled = self.notes()
        self.dims = []
        for axis in range(3):
            pos = [round(p, 6) for p in self.drawn.positions(axis)]
            near = lambda v: min(pos, key=lambda p: abs(p - v))  # noqa: E731, B023
            up = {p: p for p in pos}

            def root(p):
                while up[p] != p:  # noqa: B023
                    p = up[p]  # noqa: B023
                return p

            for a, b in settled[axis]:
                a, b = near(a), near(b)
                if root(a) == root(b):
                    raise NoRoom("a note says what is known")
                up[root(a)] = root(b)
            places = [(v, k == 2) for v in self.views for k in (0, 2) if ORIENT[v][k] == axis]
            anchors = {(p, w): self.anchor(w[0], w[1], p) for p in pos for w in places}
            options = []
            lo, hi = pos[0], pos[-1]
            for a, b in itertools.combinations(pos, 2):
                for w in places:
                    x, y = anchors[a, w], anchors[b, w]
                    if x is None or y is None:
                        continue
                    across_size = self.size[ORIENT[w[0]][0 if w[1] else 2]]
                    for side in (-1, 1):
                        far = sum((across_size - e[1]) if side > 0 else e[0] for e in (x, y)) / across_size
                        cost = 0.9 * far + (not x[2]) * 0.5 + (not y[2]) * 0.5 + rng.gumbel(0, 0.25)
                        if (a, b) == (lo, hi):
                            cost -= 6
                        elif a == lo or b == hi:
                            cost += s.chain
                        elif pos.index(b) - pos.index(a) == 1:
                            cost += 1 - s.chain
                        else:
                            cost += 1.2
                        if (b - a) * self.scale < 11:
                            cost += 0.4
                        options.append((cost, a, b, w, side))
            for _, a, b, w, side in sorted(options, key=lambda o: o[0]):
                if root(a) != root(b):
                    up[root(a)] = root(b)
                    self.dims.append(Dim(w[0], w[1], side, axis, a, b))
            if len({root(p) for p in pos}) > 1:
                raise NoRoom(f"{self.drawn.name}: a position along {'xyz'[axis]} that no view shows")
        for d in self.dims:
            t = self.true[d.axis]
            key = {round(k, 6): v for k, v in t.items()}
            real = abs(key[d.b] - key[d.a])
            d.text = number(real, s)
            d.off = abs(real - (d.b - d.a)) > 0.05
        off = [d for d in self.dims if d.off]
        for d in rng.permutation(np.array(off, dtype=object))[: s.strike] if off else []:
            d.old = number(round((d.b - d.a) * 2) / 2, s)
            if d.old == d.text:
                d.old = ""
        for d in self.dims:
            if not d.old and rng.random() < 0.08 and "±" not in d.text:
                d.text += "±" + number(float(rng.choice([0.1, 0.2, 0.05])), s)

    def spans(self, d: Dim) -> tuple:
        """Along the dimension line on paper: the line, the text, everything. Numbers relative to the view's origin."""
        a, b = sorted(self._pos(d.view, d.upright, v) * self.scale for v in (d.a, d.b))
        h = self.s.height
        full = d.text + (" " + d.old if d.old else "")
        w = self.hand.width(full) * h
        if d.upright and not self.s.aligned:
            w = 2 * h + 2.6 if d.old else h + 1.0  # the old number below the new one
        elif d.old:
            w += 4.2
        room = b - a - (3.4 if self.s.arrow in ("tick", "dot") else 6.5)
        if self.s.text == "gap":
            room -= 2.0
        if w + 1.0 <= room:
            m = (a + b) / 2
            return (a, b), (m - w / 2, m + w / 2), (a, b), False
        end = d.__dict__.setdefault("end", int(self.rng.choice([-1, 1])))
        reach = 6.5 if self.s.arrow not in ("tick", "dot") else 3.5
        t = (b + reach, b + reach + w) if end > 0 else (a - reach - w, a - reach)
        return (a, b), t, (min(a - reach, t[0] - 1), max(b + reach, t[1] + 1)), True

    def lanes(self) -> None:
        """Dimension lines side by side, short ones inside, and no extension line through a number."""
        groups = {}
        for d in self.dims:
            groups.setdefault((d.view, d.upright, d.side), []).append(d)
        self.need, self.step = {}, {}
        for key, ds in groups.items():
            lanes = []
            for d in sorted(ds, key=lambda d: self.spans(d)[0][1] - self.spans(d)[0][0]):
                (a, b), _, (lo, hi), _ = self.spans(d)
                k = 0
                for i, lane in enumerate(lanes):
                    for o in lane:
                        (oa, ob), ot, (olo, ohi), _ = self.spans(o)
                        if lo < ohi + 1.5 and olo - 1.5 < hi:
                            # two dimensions that only share an extension line may lie on one line
                            touch = abs(a - ob) < 0.01 or abs(b - oa) < 0.01
                            if not (touch and lo >= olo - 1e9 and (min(hi, ohi) - max(lo, olo)) < 0.02):
                                k = max(k, i + 1)
                        if any(ot[0] - 1.2 < p < ot[1] + 1.2 for p in (a, b)) and k > i:
                            raise NoRoom("a line through a number")
                if k == len(lanes):
                    lanes.append([])
                lanes[k].append(d)
                d.lane = k
            # extension lines of outer lanes against numbers of inner lanes
            for d in ds:
                (a, b), *_ = self.spans(d)
                for o in ds:
                    if o.lane < d.lane:
                        ot = self.spans(o)[1]
                        if any(ot[0] - 1.0 < p < ot[1] + 1.0 for p in (a, b)):
                            raise NoRoom("a line through a number")
            if len(lanes) > 5:
                raise NoRoom("too many dimension lines")
            turned = key[1] and not self.s.aligned
            wide = max((max(self.hand.width(d.text), self.hand.width(d.old)) * self.s.height for d in ds), default=0)
            self.step[key] = max(STEP, wide + 2.5) if turned else STEP
            self.need[key] = FIRST + self.step[key] * (len(lanes) - 1) + (max(wide / 2, 0) if turned else 0) + 5

    def layout(self) -> None:
        """Where the views go."""
        w, h, d = (v * self.scale for v in self.size)
        front, second, third = self.views
        n = lambda v, upright, side: self.need.get((v, upright, side), 7.0)  # noqa: E731
        s = self.s
        up, right = (1 if s.up else -1), (1 if s.right else -1)
        gx = max(n(front, True, right) + n(third, True, -right), 26.0)
        gy = max(n(front, False, up) + n(second, False, -up), 24.0)
        left = max(n(front, True, -right), n(second, True, -right))
        far = max(n(third, True, right), 7.0)
        low = max(n(front, False, -up), n(third, False, -up))
        high = max(n(second, False, up), 7.0)
        if n(second, True, right) > gx + d:
            raise NoRoom("too wide")
        width, height = left + w + gx + d + far, low + h + gy + d + high
        x0, y0, x1, y1 = FRAME[0] + 4, FRAME[1] + 4, FRAME[2] - 4, FRAME[3] - 4
        if width > x1 - x0 or height > y1 - y0:
            raise NoRoom("too big")
        for _ in range(60):
            ox = x0 + self.rng.random() * (x1 - x0 - width)
            oy = y0 + self.rng.random() * (y1 - y0 - height)
            fx = ox + (left if right > 0 else far + d + gx)
            fy = oy + (low if up > 0 else high + d + gy)
            at = {
                front: np.array([fx, fy]),
                second: np.array([fx, fy + h + gy if up > 0 else fy - gy - d]),
                third: np.array([fx + w + gx if right > 0 else fx - gx - d, fy]),
            }
            ok = True
            for v in self.views:
                a, _, b, _ = ORIENT[v]
                box = [
                    at[v][0] - n(v, True, -1),
                    at[v][1] - n(v, False, -1),
                    at[v][0] + self.size[a] * self.scale + n(v, True, 1),
                    at[v][1] + self.size[b] * self.scale + n(v, False, 1),
                ]
                ok &= box[0] > x0 - 1 and box[1] > y0 - 1 and box[2] < x1 + 1 and box[3] < y1 + 1
                ok &= not (box[2] > BLOCK[0] - 3 and box[1] < BLOCK[3] + 3)
            if ok:
                self.at = at
                return
        raise NoRoom("the title block is in the way")

    # ---- ink

    def text(
        self, t: str, at, h: float, turn: float = 0.0, kind: str = "text", strike: bool = False, under: bool = False
    ) -> None:
        """A text; `at` is the middle of it."""
        w = self.hand.width(t) * h
        c, s = math.cos(turn), math.sin(turn)
        m = np.array([[c, s], [-s, c]])
        strokes = self.hand.write(t, h)
        wide = [f(p[:, 0].min() if f is min else p[:, 0].max() for p in strokes) for f in (min, max)]
        for p in strokes:
            self.sheet.ink.append(Ink(kind, (p - (sum(wide) / 2, h / 2)) @ m + at))
        extra = []
        if strike:
            r = self.rng.normal(0, 0.25, 2)
            extra.append([(-w / 2 - 0.7, r[0]), (w / 2 + 0.7, r[1])])
        if under:
            extra.append([(-w / 2, -h / 2 - 0.9), (w / 2, -h / 2 - 0.9)])
        for e in extra:
            self.sheet.ink.append(Ink(kind, np.array(e) @ m + at))
        q = np.array([(-w / 2, -h / 2), (w / 2, h / 2)]) @ m + at
        self.sheet.texts.append((t, (*q.min(axis=0), *q.max(axis=0))))
        self._fill(self.words, (*q.min(axis=0), *q.max(axis=0)), 0.4)

    def _fill(self, mask, box, margin=0.0) -> None:
        x0, y0, x1, y1 = (int(round(2 * v)) for v in (box[0] - margin, box[1] - margin, box[2] + margin, box[3] + margin))
        mask[max(y0, 0) : y1 + 1, max(x0, 0) : x1 + 1] = True

    def _trace(self, mask, a, b) -> None:
        n = int(np.hypot(b[0] - a[0], b[1] - a[1]) * 4) + 2
        q = np.round(2 * np.linspace(a, b, n)).astype(int)
        q = q[(q >= 0).all(axis=1) & (q[:, 0] < mask.shape[1]) & (q[:, 1] < mask.shape[0])]
        mask[q[:, 1], q[:, 0]] = True

    def arrow(self, tip, way) -> None:
        """An arrow head at `tip` that points along `way`."""
        tip, way = np.array(tip, float), np.array(way, float)
        n = np.array([-way[1], way[0]])
        kind, r = self.s.arrow, self.rng
        length = 3.0 * (1 + r.normal(0, 0.06))
        if kind == "filled":
            self.sheet.ink.append(Ink("fill", np.array([tip, tip - way * length + n * 0.5, tip - way * length - n * 0.5])))
        elif kind == "open":
            self.sheet.line("thin", tip - way * length + n * 0.75, tip, tip - way * length - n * 0.75)
        elif kind == "tick":
            d = way + n if way[0] + n[0] > 0 else way - n
            d = np.array([1.0, 1.0]) if abs(way[0]) in (0, 1) or abs(way[1]) in (0, 1) else d
            d = d / np.hypot(*d)
            self.sheet.line("tick", tip - d * 1.5, tip + d * 1.5)
        else:
            t = np.linspace(0, 2 * np.pi, 15)
            self.sheet.ink.append(Ink("fill", tip + 0.65 * np.c_[np.cos(t), np.sin(t)]))

    def draw_views(self) -> None:
        for v in self.views:
            for e in self.edges[v]:
                if isinstance(e, Seg):
                    a, b = self.paper(v, e.a), self.paper(v, e.b)
                    self.sheet.line(e.kind, a, b)
                    self._trace(self.busy, a, b)
                else:
                    t = np.radians(np.linspace(e.lo, e.hi, max(int((e.hi - e.lo) / 4), 8)))
                    p = self.paper(v, np.c_[e.c[0] + e.r * np.cos(t), e.c[1] + e.r * np.sin(t)])
                    self.sheet.ink.append(Ink(e.kind, p))
                    for a, b in itertools.pairwise(p):
                        self._trace(self.busy, a, b)
            for c in self._centres(v):
                if c[0] == "cross":
                    m, r = self.paper(v, c[1]), c[2] * self.scale + 2.5
                    ends = [(m - (r, 0), m + (r, 0)), (m - (0, r), m + (0, r))]
                else:
                    a, b = self.paper(v, c[1]), self.paper(v, c[2])
                    e = (b - a) / np.hypot(*(b - a)) * 2.5
                    ends = [(a - e, b + e)]
                for a, b in ends:
                    self.sheet.line("centre", a, b)
                    self._trace(self.busy, a, b)
            a, _, b, _ = ORIENT[v]
            self.boxes[v] = (*self.at[v], *(self.at[v] + np.array([self.size[a], self.size[b]]) * self.scale))

    def draw_dims(self) -> None:
        s = self.s
        for d in self.dims:
            i = 1 if d.upright else 0
            a, _, b, _ = ORIENT[d.view]
            across_size = self.size[a if d.upright else b] * self.scale
            off = FIRST + d.lane * self.step[d.view, d.upright, d.side]
            level = self.at[d.view][1 - i] + (across_size + off if d.side > 0 else -off)
            base = self.at[d.view][i]
            (lo, hi), (t0, t1), _, outside = self.spans(d)
            lo, hi, t0, t1 = (base + v for v in (lo, hi, t0, t1))
            put = lambda along, over: (over, along) if d.upright else (along, over)  # noqa: E731, B023
            for value in (d.a, d.b):
                x = self.anchor(d.view, d.upright, value)
                start = self.at[d.view][1 - i] + (x[1] if d.side > 0 else x[0]) * self.scale + d.side * 1.0
                at = base + self._pos(d.view, d.upright, value) * self.scale
                p, q = put(at, start), put(at, level + d.side * 1.8)
                self.sheet.line("thin", p, q)
                self._trace(self.busy, p, q)
            h = s.height
            above = s.text == "above" and (not d.upright or s.aligned)
            gap = [(t0 - 1.2, t1 + 1.2)] if not above else []
            way = np.array(put(1.0, 0.0))
            if outside:
                ends = [
                    (min(lo - 6.0, t0 - 0.5 if above else 1e9), lo),
                    (lo, hi),
                    (hi, max(hi + 6.0, t1 + 0.5 if above else -1e9)),
                ]
                if s.arrow in ("tick", "dot"):
                    ends = [(min(lo - 2, t0 - 0.5 if above else 1e9), max(hi + 2, t1 + 0.5 if above else -1e9))]
                    self.arrow(put(lo, level), way), self.arrow(put(hi, level), -way)
                else:
                    ends = [e for k, e in enumerate(ends) if k != 1 or self.rng.random() < 0.5 or (hi - lo) > 7]
                    self.arrow(put(lo, level), way), self.arrow(put(hi, level), -way)
            else:
                ends = [(lo, hi)]
                self.arrow(put(lo, level), -way), self.arrow(put(hi, level), way)
            for e0, e1 in ends:
                for g0, g1 in gap:
                    if g0 < e1 and g1 > e0:
                        if e0 < g0:
                            self.sheet.line("thin", put(e0, level), put(g0, level))
                            self._trace(self.busy, put(e0, level), put(g0, level))
                        e0 = g1
                if e0 < e1:
                    self.sheet.line("thin", put(e0, level), put(e1, level))
                    self._trace(self.busy, put(e0, level), put(e1, level))
            turn = math.pi / 2 if d.upright and s.aligned else 0.0
            m = (t0 + t1) / 2
            over = level + ((-1 if d.upright else 1) * (h / 2 + 0.9) if above else 0)
            under = s.underline and d.off and not d.old
            if not d.old:
                self.text(d.text, put(m, over), h, turn, under=under)
            elif d.upright and not s.aligned:
                self.text(d.text, (over, m + h / 2 + 0.8), h, 0)
                self.text(d.old, (over, m - h / 2 - 0.8), h, 0, strike=True)
            else:
                w0, w1 = self.hand.width(d.text) * h, self.hand.width(d.old) * h
                total = t1 - t0
                self.text(d.text, put(t0 + w0 / 2, over), h, turn)
                self.text(d.old, put(t0 + total - w1 / 2 - 0.8, over), h, turn, strike=True)

    def draw_calls(self) -> None:
        """Notes with an arrow, wherever there is room for them."""
        h, rng = self.s.height, self.rng
        for c in sorted(self.calls, key=lambda c: -len(c.text)):
            m, r = self.paper(c.view, c.tip), c.r * self.scale
            w = self.hand.width(c.text) * h
            best = None
            if c.arc:
                angles = [math.radians(v) for v in np.linspace(c.arc[0] + 18, c.arc[1] - 18, 5)]
                angles = [(a, side) for a in angles for side in (1, -1)]
            else:
                angles = [(math.radians(q * 90 + v), 1) for q in range(4) for v in (28, 37, 45, 53, 62)]
            for a, side in angles:
                e = np.array([math.cos(a), math.sin(a)])
                tip = m + e * r
                go = e * side
                if abs(go[0]) < 0.3:
                    continue
                for length in (*np.arange(7, 60, 3.0),):
                    elbow = tip + go * length
                    d = 1 if go[0] > 0 else -1
                    end = elbow + (d * 4.0, 0)
                    box = (
                        min(end[0] + d * 1.0, end[0] + d * (1 + w)),
                        end[1] - h / 2,
                        max(end[0] + d, end[0] + d * (1 + w)),
                        end[1] + h / 2,
                    )
                    if box[0] < FRAME[0] + 3 or box[2] > FRAME[2] - 3 or box[1] < FRAME[1] + 3 or box[3] > FRAME[3] - 3:
                        break
                    if box[2] > BLOCK[0] - 2 and box[1] < BLOCK[3] + 2:
                        continue
                    j = [int(round(2 * v)) for v in (box[0] - 1.6, box[1] - 1.6, box[2] + 1.6, box[3] + 1.6)]
                    if self.busy[j[1] : j[3], j[0] : j[2]].any() or self.words[j[1] : j[3], j[0] : j[2]].any():
                        continue
                    path = np.zeros_like(self.words)
                    self._trace(path, tip, elbow), self._trace(path, elbow, end)
                    if (path & self.words).any():
                        continue
                    k = int((path & self.busy).sum())
                    inside = any(b[0] < (box[0] + box[2]) / 2 < b[2] and b[1] < end[1] < b[3] for b in self.boxes.values())
                    cost = length / 10 + 0.8 * k + 2 * inside + rng.random()
                    if best is None or cost < best[0]:
                        best = cost, tip, elbow, end, box, go
            if best is None:
                raise NoRoom(f"no place for {c.text}")
            _, tip, elbow, end, box, go = best
            self.sheet.line("thin", tip, elbow, end)
            self._trace(self.busy, tip, elbow), self._trace(self.busy, elbow, end)
            arrow, self.s.arrow = self.s.arrow, "filled" if self.s.arrow in ("tick", "dot") else self.s.arrow
            self.arrow(tip, -go)
            self.s.arrow = arrow
            self.text(c.text, ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2), h)

    def clashes(self) -> None:
        """Nothing is written over something else or over the frame, and no line but its own strike runs through a number."""
        boxes = [b for _, b in self.sheet.texts]
        for x0, y0, x1, y1 in (*boxes, *((*e.pts.min(axis=0), *e.pts.max(axis=0)) for e in self.sheet.ink)):
            if min(x0 - FRAME[0], y0 - FRAME[1], FRAME[2] - x1, FRAME[3] - y1) < 1 or (x1 > BLOCK[0] - 1 and y0 < BLOCK[3] + 1):
                raise NoRoom("something on the frame")
        for a, b in itertools.combinations(boxes, 2):
            over = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
            if (over[0] > -3.2 and over[1] > -0.3) or (
                over[1] > -3.2 and over[0] > -0.3 and a[3] - a[1] > a[2] - a[0] and b[3] - b[1] > b[2] - b[0]
            ):
                raise NoRoom("two numbers in one place")
        for e in self.sheet.ink:
            if e.kind == "text":
                continue
            p = e.pts
            for a, b in itertools.pairwise(p):
                q = np.linspace(a, b, max(int(np.hypot(*(b - a)) * 2), 2))
                for x0, y0, x1, y1 in boxes:
                    if ((q[:, 0] > x0 - 0.2) & (q[:, 0] < x1 + 0.2) & (q[:, 1] > y0 - 0.2) & (q[:, 1] < y1 + 0.2)).any():
                        raise NoRoom("a line through a number")

    def draw_frame(self) -> None:
        sh, (x0, y0, x1, y1) = self.sheet, FRAME
        sh.line("frame", (x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0))
        for i in range(1, 8):
            x = x0 + (x1 - x0) * i / 8
            sh.line("thin", (x, y0), (x, y0 - 4)), sh.line("thin", (x, y1), (x, y1 + 4))
        for i in range(1, 6):
            y = y0 + (y1 - y0) * i / 6
            sh.line("thin", (x0, y), (x0 - 4, y)), sh.line("thin", (x1, y), (x1 + 4, y))
        b0, b1, b2, b3 = BLOCK
        sh.line("frame", (b0, b1), (b0, b3), (b2, b3))
        sh.line("thin", (b0, 37), (b2, 37)), sh.line("thin", (b0, 23), (342, 23))
        sh.line("thin", (342, b1), (342, 37)), sh.line("thin", (300, b1), (300, 23)), sh.line("thin", (376, b1), (376, 37))
        big = 5.0
        t = self.now.title
        room = b2 - b0 - 8
        size = min(big, room / max(self.hand.width(t), 1))
        self.text(t, ((b0 + b2) / 2, 43.5), size)
        i = self.info
        self.text(i["company"], ((b0 + 342) / 2, 30), min(4.0, 82 / self.hand.width(i["company"])))
        for x, head, body in ((276, "DRG NO", i["number"]), (321, "SCALE", {2.0: "2:1", 1.0: "1:1", 0.5: "1:2"}[self.scale])):
            self.text(head, (x - 12, 20.8), 1.8), self.text(body, (x, 15.0), 3.2)
        self.text("MATL", (381, 34.3), 1.8), self.text(i["material"], (393, 28), min(2.6, 30 / self.hand.width(i["material"])))
        self.text("DRAWN", (382, 20.8), 1.8), self.text(i["drawn"], (393, 15), 2.6)
        self.symbol((359, 23.5))

    def symbol(self, at) -> None:
        """Which projection it is: a cone from the side, and from its small end."""
        x, y = at
        first = self.s.projection == "first"
        cone, eye = (x - 8, x + 8) if first else (x + 8, x - 8)
        sh = self.sheet
        sh.line(
            "symbol",
            (cone - 5.5, y - 2.2),
            (cone - 5.5, y + 2.2),
            (cone + 5.5, y + 4.4),
            (cone + 5.5, y - 4.4),
            (cone - 5.5, y - 2.2),
        )
        t = np.linspace(0, 2 * np.pi, 40)
        for r in (2.2, 4.4):
            sh.ink.append(Ink("symbol", np.c_[eye + r * np.cos(t), y + r * np.sin(t)]))
        sh.line("centre", (cone - 7, y), (cone + 7, y)), sh.line("centre", (eye - 6, y), (eye + 6, y))
        sh.line("centre", (eye, y - 6), (eye, y + 6))

    def make(self) -> Sheet:
        """Try until everything has its place."""
        why = {}
        for scale in (2.0, 1.0):
            if max(self.size) * scale > 180:
                continue
            for _ in range(140):
                self.scale, self.sheet, self.boxes = scale, Sheet(), {}
                self.busy = np.zeros((int(SHEET[1] * 2) + 2, int(SHEET[0] * 2) + 2), bool)
                self.words = self.busy.copy()
                try:
                    self.plan()
                    self.lanes()
                    self.layout()
                    self.draw_views()
                    self.draw_dims()
                    self.draw_calls()
                    self.clashes()
                    self.draw_frame()
                    return self.sheet
                except NoRoom as e:
                    why[str(e)] = why.get(str(e), 0) + 1
        raise NoRoom(f"{self.now.name}: {why}")
