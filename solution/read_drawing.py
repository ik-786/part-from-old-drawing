"""Reads an old machine drawing and says which points lie inside the part.

    python read_drawing.py FOLDER OUTPUT

From the scan to the part:

Sheet        the ink without paper and stains, straight and flat; pens, bold lines; the three views
Reader       single letters, learnt from the shapes on docs/letters.png, and the grammar of numbers and notes
dimensions   which number belongs to which two extension lines
Space        the views together: places on the three axes instead of places on paper
Lengths      real distances between these places
circles, corners, point    what may be round or cut off, and which note is about it
depths       from where to where holes and bosses go
Cells        which blocks between the places are full: the best explanation of all bold and dashed lines at once
Solid        the part in real millimetres
"""

from __future__ import annotations

import itertools
import re
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

MM = 8  # pixels per millimetre of paper once the sheet is straight
FRAME = (390.0, 277.0)  # the frame of the sheet
PAD = 16  # pixels kept outside the frame
THIN = 0.22  # millimetres; the usual pen for thin lines
BLOCK = (158.0, 40.0)  # the title block in its lower right corner


# ---------------------------------------------------------------- the sheet


def ink_of(img: np.ndarray) -> np.ndarray:
    """How much ink there is at every pixel, about 1 in the middle of a thick line. Paper and stains are 0."""
    g = img.astype(np.float32) @ np.array([0.2, 0.5, 0.3], np.float32)
    h, w = g.shape
    small = cv2.resize(g, (w // 4, h // 4), interpolation=cv2.INTER_AREA)
    base = cv2.medianBlur(small.clip(0, 255).astype(np.uint8), 31).astype(np.float32)
    base = cv2.resize(cv2.GaussianBlur(base, (0, 0), 4), (w, h), interpolation=cv2.INTER_LINEAR)
    d = g - base
    mid = d[h // 6 : -h // 6, w // 6 : -w // 6]
    blue = np.percentile(mid, 99.7) > -np.percentile(mid, 0.3)
    d = d if blue else -d
    return np.clip(d / max(np.percentile(d[h // 6 : -h // 6, w // 6 : -w // 6], 99.85), 20), -0.2, 1.5)


def straighten(ink: np.ndarray) -> np.ndarray:
    """The inside of the frame, straight, with y upwards turned into rows that go down as usual."""
    h, w = ink.shape
    thick = (ink > 0.4).astype(np.uint8)
    dark = np.pad(thick, 20, constant_values=1)  # beside the paper the scanner sees nothing; no pen is so wide
    dark = cv2.dilate(cv2.morphologyEx(dark, cv2.MORPH_OPEN, np.ones((15, 15), np.uint8)), np.ones((5, 5), np.uint8))[
        20:-20, 20:-20
    ]
    thick = cv2.morphologyEx(thick * (1 - dark), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    thick = cv2.morphologyEx(thick, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(thick, connectivity=8)
    best = None
    for i in range(1, n):
        x, y, bw, bh, area = st[i]
        if bw > 0.75 * w and bh > 0.75 * h and (best is None or area > st[best][4]):
            best = i
    if best is None:  # the frame is broken: take everything thick that is not at the rim
        m = thick.copy()
        for i in range(1, n):
            x, y, bw, bh, _ = st[i]
            if x <= 2 or y <= 2 or x + bw >= w - 2 or y + bh >= h - 2 or max(bw, bh) < 300:
                m[lab == i] = 0
    else:
        m = (lab == best).astype(np.uint8)
    ys, xs = np.nonzero(m)
    x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()

    def side(axis: int, low: bool):
        """Fit the outermost pixels on one side with a line."""
        a = m if axis == 0 else m.T  # for axis 0 the side runs along the columns
        lo, hi = (x0, x1) if axis == 0 else (y0, y1)
        t = np.arange(int(lo + 0.06 * (hi - lo)), int(hi - 0.06 * (hi - lo)))
        s = a[:, t]
        v = np.argmax(s, axis=0) if low else s.shape[0] - 1 - np.argmax(s[::-1], axis=0)
        ok = s.any(axis=0)
        t, v = t[ok].astype(float), v[ok].astype(float)
        for _ in range(12):
            c = np.polyfit(t, v, 1)
            e = np.abs(np.polyval(c, t) - v)
            keep = e < max(2.5 * np.median(e), 2.0)
            if keep.all():
                break
            t, v = t[keep], v[keep]
        return c

    top, bottom, left, right = side(0, True), side(0, False), side(1, True), side(1, False)

    def corner(r, c):
        y = (r[0] * c[1] + r[1]) / (1 - r[0] * c[0])
        return c[0] * y + c[1], y

    e = 0.35 * MM  # the fitted lines are the outer rim of a line 0.7 mm wide
    src = np.float32([corner(top, left), corner(top, right), corner(bottom, right), corner(bottom, left)])
    fw, fh = FRAME[0] * MM, FRAME[1] * MM
    dst = np.float32([(-e, -e), (fw + e, -e), (fw + e, fh + e), (-e, fh + e)]) + PAD
    return cv2.warpPerspective(
        ink, cv2.getPerspectiveTransform(src, dst), (int(fw) + 2 * PAD, int(fh) + 2 * PAD), flags=cv2.INTER_CUBIC, borderValue=0
    )


# ---------------------------------------------------------------- lines


def directed(ink: np.ndarray, length: int, upright: bool) -> np.ndarray:
    """Only what belongs to straight pieces of at least some length along one direction."""
    b = (ink > 0.33).astype(np.uint8)
    b = cv2.dilate(b, np.ones((1, 3) if upright else (3, 1), np.uint8))
    return cv2.morphologyEx(b, cv2.MORPH_OPEN, np.ones((length, 1) if upright else (1, length), np.uint8))


def spread(ink: np.ndarray, k: int, n: int = 17) -> np.ndarray:
    """How far the ink of a level (k = 0) or upright line reaches to both sides: its variance across. Faded ink does not change it."""
    a = ink if k == 1 else ink.T
    a = cv2.boxFilter(np.where(a > 0.08, a, 0).astype(np.float32), -1, (1, n))
    d = np.arange(-5, 6, dtype=np.float32)
    m0, m1, m2 = (cv2.filter2D(a, -1, (d**q)[None]) for q in (0, 1, 2))
    m0 = np.maximum(m0, 1e-3)
    v = m2 / m0 - (m1 / m0) ** 2
    return v if k == 1 else v.T


def widths(ink: np.ndarray, k: int, blur: float, n: int = 17) -> np.ndarray:
    """For level or upright lines: how wide the line through a pixel is, in millimetres. 0 where there is none."""
    on = directed(ink, 13, k == 1)
    near = cv2.dilate(on, np.ones((3, 1) if k == 0 else (1, 3), np.uint8))  # letters beside a line do not count
    return np.where(on > 0, np.sqrt(np.maximum(12 * (spread(np.where(near > 0, ink, 0), k, n) - blur), 0.1)) / MM, 0).astype(
        np.float32
    )


def _runs(ink: np.ndarray, upright: bool) -> list:
    """The course of every long straight line: arrays of (along, across)."""
    a = ink.T if upright else ink
    on = directed(a, 41, False)
    n, lab, st, _ = cv2.connectedComponentsWithStats(on, connectivity=8)
    out = []
    for i in range(1, n):
        x, y, w, h, area = st[i]
        if w < 130 or area > 9.5 * w or h > 26:
            continue
        part = np.where(lab[y : y + h, x : x + w] == i, np.clip(a[y : y + h, x : x + w], 0.05, 1), 0)
        t = np.arange(4, w - 4, 8)
        m = np.add.reduceat(part[:, : t[-1] + 8], t, axis=1)
        mass = m.sum(axis=0)
        v = (m * np.arange(h)[:, None]).sum(axis=0) / np.maximum(mass, 1e-9) + y
        ok = mass > 2
        if ok.sum() > 10:
            out.append(np.c_[t[ok] + x + 3.5, v[ok]])
    return out


def flatten(ink: np.ndarray) -> np.ndarray:
    """Old paper is not flat. Shift everything gently so that all long lines are straight, and level or upright."""
    h, w = ink.shape
    knot = 180.0
    shifts = []
    for upright in (False, True):
        along, across = (h, w) if upright else (w, h)
        na, nb = int(along / knot) + 4, int(across / knot) + 4

        def basis(q, n):
            """Cubic B-splines."""
            u = np.asarray(q, float)[:, None] / knot + 1 - np.arange(n)[None]  # noqa: B023
            u = np.abs(u)
            return np.where(u < 1, 2 / 3 - u**2 + u**3 / 2, np.where(u < 2, (2 - u) ** 3 / 6, 0))

        runs = _runs(ink, upright)
        ends = (PAD, across - PAD - 1)
        rows, rhs, group, weight = [], [], [], []
        for k, r in enumerate(runs):
            at = np.median(r[:, 1])
            rows.append((basis(r[:, 0], na)[:, :, None] * basis(r[:, 1], nb)[:, None, :]).reshape(len(r), -1))
            rim = [e for e in ends if abs(at - e) < 12 and len(r) > 0.3 * along / 8]
            rhs.append((rim[0] if rim else 0.0) - r[:, 1])
            group.append(np.full(len(r), -1 if rim else k))
            weight.append(np.ones(len(r)))
        f, y, g, wt = np.concatenate(rows), np.concatenate(rhs), np.concatenate(group), np.concatenate(weight)
        d2 = lambda n: np.diff(np.eye(n), 2, axis=0)  # noqa: E731
        stiff = np.r_[np.kron(d2(na), np.eye(nb)), np.kron(np.eye(na), d2(nb))] * 0.25
        hold = np.eye(na * nb) * 0.03
        reg = stiff.T @ stiff + hold.T @ hold
        for _ in range(6):
            # the place of a line is free: take its mean away
            fm, ym = f.copy(), y.copy()
            for k in np.unique(g):
                if k >= 0:
                    i = g == k
                    ww = wt[i] / max(wt[i].sum(), 1e-9)
                    fm[i] -= (f[i] * ww[:, None]).sum(axis=0)
                    ym[i] -= (y[i] * ww).sum()
            c = np.linalg.solve((fm * wt[:, None]).T @ fm + reg, (fm * wt[:, None]).T @ ym)
            e = np.abs(fm @ c - ym)
            wt = 1 / (1 + (e / 1.5) ** 2) ** 2
        # the shift on a coarse grid of the straight sheet, by going back
        ga, gb = np.arange(0, along + 24, 24.0), np.arange(0, across + 24, 24.0)
        fa, c = basis(ga, na), c.reshape(na, nb)
        back = np.tile(gb, (len(ga), 1))
        for _ in range(3):
            fb = basis(back.ravel(), nb).reshape(len(ga), len(gb), nb)
            back = gb[None] - np.einsum("ai,ij,abj->ab", fa, c, fb)
        shifts.append((back - gb[None]).astype(np.float32))

    def full(s):
        m = np.float32([[24, 0, 0], [0, 24, 0]])
        return cv2.warpAffine(s, m, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)

    my = np.arange(h, dtype=np.float32)[:, None] + full(shifts[0].T)
    mx = np.arange(w, dtype=np.float32)[None, :] + full(shifts[1])
    return cv2.remap(ink, mx, my, cv2.INTER_CUBIC, borderValue=0)


def tops(p: np.ndarray, least: float, n: int) -> list:
    """Positions of the tops of a profile, sums over `n` of it, as far apart."""
    q = np.convolve(p, np.ones(n), "same")
    out = []
    for i in np.argsort(-q):
        if q[i] < least:
            break
        if all(abs(i - j) > n for j in out):
            out.append(int(i))
    r = []
    for i in sorted(out):
        j = np.arange(max(i - n // 2, 0), min(i + n // 2 + 1, len(p)))
        r.append(float((j * p[j]).sum() / max(p[j].sum(), 1e-9)))
    return r


class Sheet:
    def __init__(self, img: np.ndarray):
        self.ink = flatten(straighten(ink_of(img)))
        self.blur, self.bold_from = self._pens()
        self.wide = [widths(self.ink, k, self.blur) for k in (0, 1)]
        self.level, self.upright = np.zeros(0), np.zeros(0)
        self.boxes = self._views()
        self.views = {k: View(self, self.boxes[k]) for k in ("front", "second", "third")}

    def _outside(self, m: np.ndarray, e: int = PAD + 20) -> np.ndarray:
        """Without the frame and the title block."""
        m = m.copy()
        m[-int(BLOCK[1] * MM) - PAD - 8 :, -int(BLOCK[0] * MM) - PAD - 8 :] = 0
        m[:e], m[-e:], m[:, :e], m[:, -e:] = 0, 0, 0, 0
        return m

    def _pens(self) -> tuple:
        """Two kinds of long lines: thin ones and those of the outline. What makes the thin ones wide, and where is the border?"""
        v, top = [], cv2.dilate(self.ink, np.ones((7, 7), np.uint8))
        for k in (0, 1):
            long = cv2.morphologyEx(
                directed(self.ink, 41, k == 1), cv2.MORPH_OPEN, np.ones((1, 61) if k == 0 else (61, 1), np.uint8)
            )
            v.append(spread(self.ink, k)[(self._outside(long) > 0) & (self.ink > 0.6 * top)])
        v = np.concatenate(v)
        a, b = 1.2, 3.0
        for _ in range(20):
            up = v > (a + b) / 2
            a, b = float(np.median(v[~up])), float(np.median(v[up]))
        blur = a - (THIN * MM) ** 2 / 12
        bold = np.sqrt(12 * (b - blur)) / MM
        return blur, float(np.sqrt(1.45 * THIN * bold))  # hidden lines are between the two

    def _bold(self, k: int, border: float, least: int) -> np.ndarray:
        """The level (k = 0) or upright lines of the outline, where they are bold for some length. Arrow heads are 3 mm long."""
        m = (widths(self.ink, k, self.blur, 5) > border).astype(np.uint8)
        line = lambda n: np.ones((1, n) if k == 0 else (n, 1), np.uint8)  # noqa: E731
        return self._outside(cv2.morphologyEx(cv2.morphologyEx(m, cv2.MORPH_CLOSE, line(3)), cv2.MORPH_OPEN, line(least)))

    def _views(self) -> dict:
        """The boxes of the three views, by their place: front, second (above or below), third (left or right)."""
        level, upright = self._bold(0, self.bold_from, 41), self._bold(1, self.bold_from, 41)
        self.almost = [self._bold(k, 1.45 * THIN, 27) for k in (0, 1)]  # some of the outline is drawn thinner than it should be
        m = cv2.max(level, upright)
        self.level, self.upright = level, upright
        # round corners: whatever is as wide, in any direction, and hangs together with that
        disc = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13)).astype(np.float32)
        any_way = cv2.filter2D(np.where(self.ink > 0.12, self.ink, 0), -1, disc) / 13 / MM
        grow = cv2.max(((any_way > self.bold_from) & (self.ink > 0.35)).astype(np.uint8), m)
        grow = cv2.morphologyEx(self._outside(grow), cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
        n, lab = cv2.connectedComponents(grow, connectivity=8)
        size = np.bincount(lab[m > 0], minlength=n)
        near = ((size > 4 * MM * 3) & (np.arange(n) > 0))[lab].astype(np.uint8)
        near = cv2.morphologyEx(near, cv2.MORPH_CLOSE, np.ones((13, 13), np.uint8))
        self.near = near
        n, lab = cv2.connectedComponents(near, connectivity=8)
        boxes = []
        for i in range(1, n):
            inside = lab == i  # leaders and arrows hang on, but they are no long thick lines across
            col = cv2.boxFilter((inside & (upright > 0)).sum(axis=0).astype(np.float32)[None], -1, (7, 1), normalize=False)[0]
            row = cv2.boxFilter((inside & (level > 0)).sum(axis=1).astype(np.float32)[None], -1, (7, 1), normalize=False)[0]
            keep = (inside & (upright > 0) & (col > 3 * 4 * MM)[None]) | (inside & (level > 0) & (row > 3 * 4 * MM)[:, None])
            ys, xs = np.nonzero(keep)
            if len(xs) > 150:
                boxes.append(
                    [
                        *np.percentile(xs, [0.5]),
                        *np.percentile(ys, [0.5]),
                        *np.percentile(xs, [99.5]),
                        *np.percentile(ys, [99.5]),
                    ]
                )
        return self._refine(self._three(boxes), level, upright)

    def _refine(self, b: dict, level: np.ndarray, upright: np.ndarray) -> dict:
        """The outermost lines of a view are there in the view beside it, too. What only one of them has is something else."""

        def peaks(box, across: bool, sure: bool = True) -> list:
            """Positions of bold lines in a view, upright ones for across."""
            x0, y0, x1, y1 = (int(v) for v in (box[0] - 14, box[1] - 14, box[2] + 15, box[3] + 15))
            x0, y0 = max(x0, 0), max(y0, 0)
            m = (upright if across else level) if sure else self.almost[int(across)]
            p = m[y0:y1, x0:x1].sum(axis=0 if across else 1).astype(float)
            return [v + (x0 if across else y0) for v in tops(p, 53, 9)]

        def pairs(a, b, across: bool, near) -> list:
            """Lines that two views share; in one of them they are surely bold, in the other almost."""
            p, q = [(peaks(v, across), peaks(v, across, False)) for v in (a, b)]
            return sorted({(u, v) for us, vs in ((p[0], q[1]), (p[1], q[0])) for u in us for v in vs if near(u, v)})

        f, s, t = b["front"], b["second"], b["third"]
        for k, other in ((0, s), (1, t)):
            # a view that came out too small: look as far as the other one goes
            lo, hi = min(f[k], other[k]), max(f[k + 2], other[k + 2])
            f[k], other[k], f[k + 2], other[k + 2] = lo, lo, hi, hi
        for k, other in ((0, s), (1, t)):
            both = {tuple(sorted(q)) for q in pairs(f, other, k == 0, lambda u, v: abs(u - v) < 14)}
            if len(both) > 1:
                f[k] = other[k] = sum(min(both)) / 2
                f[k + 2] = other[k + 2] = sum(max(both)) / 2
        ds, dt = s[3] - s[1], t[2] - t[0]
        wide = lambda q, i, more: [*q[:i], q[i] - more, *q[i + 1 : i + 2], q[i + 2] + more, *q[i + 3 :]]  # noqa: E731
        ws, wt = wide(s, 1, max(dt - ds, 0)), wide(t, 0, max(ds - dt, 0))
        p, q = peaks(ws, False), peaks(wt, True)
        p2, q2 = peaks(ws, False, False), peaks(wt, True, False)
        fit = []
        for a, d in itertools.combinations(p2, 2):
            for a2, d2 in itertools.combinations(q2, 2):
                off = abs((d - a) - (d2 - a2))
                sure = sum(any(abs(u - v) < 5 for v in w) for u, w in ((a, p), (d, p), (a2, q), (d2, q)))
                if off < 13 and sure > 2:
                    fit.append((d - a - off, a, d, a2, d2))
        if fit:
            _, s[1], s[3], t[0], t[2] = max(fit)
        b["misfit"] = (
            abs(f[0] - s[0]) + abs(f[2] - s[2]) + abs(f[1] - t[1]) + abs(f[3] - t[3]) + abs((s[3] - s[1]) - (t[2] - t[0]))
        )
        return b

    @staticmethod
    def _three(boxes: list) -> dict:
        boxes = [list(map(float, b)) for b in boxes]
        # one box inside another, or almost, belongs to it
        again = True
        while again:
            again = False
            for i in range(len(boxes)):
                for j in range(len(boxes)):
                    if i != j:
                        a, b = boxes[i], boxes[j]
                        ox = min(a[2], b[2]) - max(a[0], b[0])
                        oy = min(a[3], b[3]) - max(a[1], b[1])
                        if ox > -9 * MM and oy > -9 * MM:
                            boxes[i] = [min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])]
                            boxes.pop(j)
                            again = True
                            break
                if again:
                    break
        best = None
        for i, f in enumerate(boxes):
            for j, s in enumerate(boxes):
                for k, t in enumerate(boxes):
                    if len({i, j, k}) < 3:
                        continue
                    e = (
                        abs(f[0] - s[0])
                        + abs(f[2] - s[2])
                        + abs(f[1] - t[1])
                        + abs(f[3] - t[3])
                        + abs((s[3] - s[1]) - (t[2] - t[0]))
                    )
                    size = sum((b[2] - b[0]) + (b[3] - b[1]) for b in (f, s, t))
                    if best is None or e - 0.4 * size < best[0]:
                        best = e - 0.4 * size, e, f, s, t
        if best is None:
            raise ValueError("no three views")
        return {"front": best[2], "second": best[3], "third": best[4], "misfit": best[1]}


OUT = 1040  # pixels around a view that belong to it


class View:
    """One view: its upper left corner is at (OUT, OUT)."""

    def __init__(self, sheet: Sheet, box: list):
        x0, y0, x1, y1 = box
        y0, y1 = self._side(sheet.level, y0, x0, x1, False), self._side(sheet.level, y1, x0, x1, False)
        x0, x1 = self._side(sheet.upright, x0, y0, y1, True), self._side(sheet.upright, x1, y0, y1, True)
        self.w, self.h, self.corner = x1 - x0, y1 - y0, (x0, y0)
        w, h = int(round(self.w)) + 2 * OUT + 1, int(round(self.h)) + 2 * OUT + 1
        m = np.float32([[1, 0, x0 - OUT], [0, 1, y0 - OUT]])
        self.ink = cv2.warpAffine(sheet.ink, m, (w, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderValue=0)
        self.on = [directed(self.ink, 11, k == 1) for k in (0, 1)]
        self.wide = [widths(self.ink, k, sheet.blur) for k in (0, 1)]

    @staticmethod
    def _side(m: np.ndarray, at: float, lo: float, hi: float, upright: bool) -> float:
        """Where exactly an outer line is."""
        a = m if upright else m.T  # now the line runs along the rows
        c0 = max(int(round(at)) - 13, 0)
        p = a[int(lo) + 6 : int(hi) - 5, c0 : c0 + 27].astype(float).sum(axis=0)
        if p.sum() < 24:
            return at
        i = int(np.argmax(np.convolve(p, np.ones(5), "same")))
        j = np.arange(max(i - 3, 0), min(i + 4, len(p)))
        return float((p[j] * j).sum() / p[j].sum()) + c0

    def place(self, x: float, y: float) -> tuple:
        """Where a point of the sheet is in this view: from its upper left corner to the right and down."""
        return x - self.corner[0], y - self.corner[1]

    # ---- where lines are

    def lines(self, k: int, lo: float, hi: float) -> np.ndarray:
        """How much straight ink there is at every position (k = 1: upright lines, by column), counted from lo to hi across."""
        a = self.on[k] if k == 1 else self.on[k].T
        a = a[int(lo + OUT) : int(hi + OUT)]
        n = self.w if k == 1 else self.h
        p = a.sum(axis=0).astype(float)
        return p[OUT - 12 : OUT + int(round(n)) + 13]


def outward(ink: np.ndarray, w: float, h: float, side: str) -> np.ndarray:
    """What is beside a view, turned: rows go away from the view, columns run along it from OUT before its corner."""
    a, b = int(round(w)), int(round(h))
    if side == "top":
        return ink[OUT::-1]
    if side == "bottom":
        return ink[OUT + b :]
    return ink.T[OUT::-1] if side == "left" else ink.T[OUT + a :]


class Margin:
    """The dimensions on one side of a view."""

    def __init__(self, view: View, side: str, words: list):
        self.view, self.side = view, side
        self.boxes = [self.box(w) for w in words if w.sure > 0.3]  # where something is written
        self.clear = [(w, self.box(w)) for w in words if w.sure > 0.8 and not w.struck and len(w.text) > 1]
        self.a = np.ascontiguousarray(outward(view.ink, view.w, view.h, side))
        self.n = view.w if side in ("top", "bottom") else view.h
        self.away = directed(self.a, 13, True)  # extension lines
        self.along = directed(self.a, 13, False)  # dimension lines
        self.feet = self._feet()
        self.levels = self._levels()
        self.full = 12.0  # the ink of an arrow or a dot on one side

    def _feet(self) -> list:
        """Extension lines: where they stand, and how far out they go."""
        zone = self.away[20:72].copy()
        free = np.ones_like(zone)
        for t0, t1, r0, r1 in self.boxes:
            free[max(int(r0) - 20, 0) : max(int(r1) - 19, 0), max(int(t0) + OUT, 0) : max(int(t1) + OUT + 1, 0)] = 0
        zone *= free
        free = np.maximum(cv2.erode(free, np.ones((1, 3), np.uint8)).sum(axis=0), 20) / len(zone)
        p = zone.sum(axis=0).astype(float)
        q = np.convolve(p, np.ones(3), "same") / free
        out = []
        for i in np.argsort(-q):
            if q[i] < 0.62 * len(zone):
                break
            if any(abs(i - j) < 6 for j, _ in out) or not OUT - 10 < i < OUT + self.n + 10:
                continue
            near = self.away[:, i - 2 : i + 3].any(axis=1)
            if near[12:44].mean() < 0.65 and not (
                near[28:54].mean() > 0.6 and near[3:12].mean() > 0.6
            ):  # it has to begin at the view
                continue
            # follow it
            x, r, gap, last = float(i), 72, 0, 72
            while r < len(self.a) - 1 and gap < 18:
                c = int(round(x))
                row = self.away[r, c - 3 : c + 4]
                if row.any() or self.a[r, c - 1 : c + 2].max() > 0.2:
                    x += 0.15 * (float(np.flatnonzero(row).mean()) - 3 + c - x) if row.any() else 0.0
                    last, gap = r, 0
                else:
                    gap += 1
                r += 1
            out.append((int(i), last))
        feet = []
        for i, last in sorted(out):  # where does it meet the view?
            j = np.arange(i - 5, i + 6)
            m = np.clip(self.a[14:78, i - 5 : i + 6], 0.0, 1.0) * (self.away[14:78, i - 5 : i + 6] > 0)
            rows = np.flatnonzero(m.sum(axis=1) > 0.5)
            if len(rows) < 20:
                continue
            c = (m[rows] * j).sum(axis=1) / m[rows].sum(axis=1)
            slope, at = np.polyfit(rows + 14.0, c, 1)
            if abs(slope) < 0.12:
                t = float(at + 4 * slope) - OUT
                if feet and t - feet[-1][0] < 5:
                    feet[-1] = (feet[-1][0] + t) / 2, max(feet[-1][1], last)
                else:
                    feet.append((t, last))
        return feet

    def box(self, w) -> tuple:
        """A word here: from, to along the view, from, to away from it."""
        v = self.view
        x, y = v.place(w.x, w.y)
        t, r = {"top": (x, -y), "bottom": (x, y - v.h), "left": (y, -x), "right": (y, x - v.w)}[self.side]
        a, b = (w.w / 2, w.h / 2) if w.up == (self.side in ("left", "right")) else (w.h / 2, w.w / 2)
        return t - a, t + a, r - b, r + b

    def _levels(self) -> list:
        far = max((r for _, r in self.feet), default=0)
        if far < 76:
            return []
        p = np.convolve(self.along[: far + 6, OUT - 80 : OUT + int(self.n) + 81].sum(axis=1).astype(float), np.ones(3), "same")
        p[:62] = 0
        out = []
        for i in np.argsort(-p):
            if p[i] < 3 * 26:
                break
            if all(abs(i - j) > 26 for j in out):
                out.append(int(i))
        return sorted(out)

    def heads(self, t: float, level: int, before: float, after: float) -> tuple:
        """Ink of an arrow, a tick or a dot at a crossing, on the near side and on the far side, up to the next crossings."""
        c = int(round(t)) + OUT
        part = np.clip(self.a[level - 11 : level + 12, c - 27 : c + 28], 0, 1)
        if part.shape != (23, 55):
            return 0.0, 0.0
        part = part * (part > 0.3)
        for t0, t1, r0, r1 in self.boxes:  # a number close by is no head
            i, j = int(r0) - level + 11, int(r1) - level + 12
            if i > 11 or j < 12:
                part[max(i, 0) : max(j, 0), max(int(t0) + OUT - c + 27, 0) : max(int(t1) + OUT - c + 28, 0)] = 0
        # the dimension line itself may run a little beside its level here
        off = (
            int(np.argmax(np.convolve(np.r_[part[7:16, 2:22].sum(axis=1)] + part[7:16, 33:53].sum(axis=1), np.ones(3), "same")))
            - 4
        )
        rows = np.r_[max(off, 0) : 9 + off, 14 + off : 23 + min(off, 0)]
        lo, hi = (
            (max(int(before - t) + 40, 0) if t - before > 24 else 0),
            (min(int(after - t) + 15, 55) if after - t > 24 else 55),
        )
        for q in (before - t, after - t):  # a line close by is no head
            if 3 < abs(q) < 24:
                part[:, max(int(q) + 24, 0) : int(q) + 31] = 0
        return float(part[rows, lo:24].sum()), float(part[rows, 31:hi].sum())


class Label:
    """A word beside a view: its place along the view and away from it, and how long it is that way."""

    def __init__(self, word, t: float, r: float, length: float):
        self.word, self.t, self.r, self.length = word, t, r, length


def labels(m: Margin, words: list, turned: bool) -> list:
    """The numbers in a margin. `turned`: numbers of upright dimensions are written upwards."""
    v, side = m.view, m.side
    upright = side in ("left", "right")
    out = []
    here = [w for w in words if w.up == (upright and turned)]
    for w in itertools.chain.from_iterable((q, *q.others) for q in here):
        if w.struck or w.text[0] in "ØRC" or "×" in w.text or w.sure < 0.02:
            continue
        x, y, length = w.x, w.y, w.w
        for o in here:  # the old number beside it belongs to the middle
            if o.struck and w.key != o.key:
                dx, dy = (o.x - w.x, o.y - w.y) if not w.up else (w.y - o.y, o.x - w.x)
                if upright and not turned:
                    if abs(o.x - w.x) < 1.2 * w.h and 0 < o.y - w.y < 2.2 * w.h:
                        x, y, length = (w.x + o.x) / 2, (w.y + o.y) / 2, w.w
                elif abs(dy) < 0.4 * w.h and -6 < dx - (w.w + o.w) / 2 < 2.3 * w.h:
                    lo, hi = -w.w / 2, dx + o.w / 2
                    if w.up:
                        y = w.y - (lo + hi) / 2
                    else:
                        x = w.x + (lo + hi) / 2
                    length = hi - lo
        gx, gy = v.place(x, y)
        t, r = {"top": (gx, -gy), "bottom": (gx, gy - v.h), "left": (gy, -gx), "right": (gy, gx - v.w)}[side]
        if -OUT < t < m.n + OUT and 40 < r < OUT:
            out.append(Label(w, t, r, w.h if upright and not turned else length))
    return out


def _inked(m: Margin, span: tuple, r: float, h: float) -> bool:
    """Is there something written in a piece of a margin?"""
    a, b = int(span[0]) + OUT, int(span[1]) + OUT
    part = m.a[max(int(r - 0.45 * h), 0) : int(r + 0.45 * h), max(a, 0) : b]
    if part.size < 100:
        return False
    on = part > 0.33
    return bool(on.any(axis=0).mean() > 0.6 and on.any(axis=1).mean() > 0.8 and on.mean() > 0.1)


def _old(m: Margin, span: tuple, label: Label) -> bool:
    """Is there a crossed-out number in a piece of a margin? Nothing that can be read clearly, and its strike leaves no gaps."""
    w, r, n = label.word, label.r, int(0.7 * label.word.h)
    for c, (t0, t1, r0, r1) in m.clear:
        if c.key != w.key and c.up == w.up and t0 < span[1] - 6 and t1 > span[0] + 6 and r0 < r < r1:
            return False
    on = m.a[max(int(r - 0.45 * w.h), 0) : int(r + 0.45 * w.h), max(int(span[0]) + OUT, 0) : max(int(span[1]) + OUT, 0)] > 0.33
    return any(
        on[:, i : i + n].any(axis=0).mean() > 0.9 and on[:, i : i + n].any(axis=1).mean() > 0.7
        for i in range(0, on.shape[1] - n + 1, 2)
    )


class Fit:
    def __init__(self, score: float, a: float, b: float, label: Label, level: float):
        self.score, self.a, self.b, self.label, self.level = score, a, b, label, level
        self.value = None


def match(m: Margin, label: Label, above: bool, scale: float | None) -> list:
    """Between which two extension lines may this number stand? The best first."""
    w = label.word
    lift = (w.h / 2 + 0.9 * MM) * (1 if m.side in ("top", "left") else -1) if above else 0.0
    r0 = int(round(label.r - lift))
    if r0 < 60 or r0 + 9 > len(m.along):
        return []
    t0, t1 = int(label.t - label.length / 2 - 60) + OUT, int(label.t + label.length / 2 + 60) + OUT
    near = m.along[max(r0 - 7, 0) : r0 + 8, max(t0, 0) : t1].sum(axis=1).astype(float)
    level = max(r0 - 7, 0) + int(np.argmax(np.convolve(near, np.ones(3), "same") - 0.5 * np.abs(np.arange(len(near)) - 7)))

    def cover(a: float, b: float) -> float:
        a, b = int(round(a)) + OUT, int(round(b)) + OUT
        if b - a < 3:
            return 0.0
        return float(m.along[level - 3 : level + 4, max(a, 0) : b].any(axis=0).mean())

    feet = []
    for t, reach in m.feet:
        under = (
            m.side in ("left", "right")
            and not w.up
            and abs(t - label.t - w.h / 2 - 0.9 * MM) < 6
            and reach < label.r + w.w / 2 + 2 * MM
        )
        if reach > level + 4 and not under:  # the line under a number is no extension line
            feet.append((t, reach))
    edges = [-1e3, *(t for t, _ in feet), 1e5]
    # an extension line ends a little beyond its last dimension line
    ends = [0.5 if 4 < reach - level < 24 else 0.0 for _, reach in feet]
    feet = [(t, m.heads(t, level, edges[i], edges[i + 2])) for i, (t, _) in enumerate(feet)]
    lo, hi = label.t - label.length / 2, label.t + label.length / 2
    out = []
    for i, (a, ha) in enumerate(feet):
        for j in range(i + 1, len(feet)):
            b, hb = feet[j]
            if a < label.t < b:
                mid = (a + b) / 2
                off = abs(label.t - mid)
                lo_, hi_ = lo, hi
                if off > 6:  # is there an old number beside it, crossed out?
                    if m.side in ("left", "right") and not w.up:
                        other, span = abs(label.t + w.h / 2 + 0.8 * MM - mid), (label.t + w.h / 2 + 4, label.t + 1.5 * w.h + 10)
                        old = other + 2 < off and _inked(m, span, label.r, w.h)
                    else:  # both together are in the middle
                        other, long, end = 0.0, 2 * (hi - mid if w.up else mid - lo), 1.3 * w.h
                        span = (hi - long - 4, hi - long + end) if w.up else (lo + long - end, lo + long + 4)
                        old = 1.35 * w.w < long < w.w + 240 and _old(m, span, label)
                    if old:
                        off, lo_, hi_ = other + 2, min(lo, span[0]), max(hi, span[1])
                if above:
                    line = cover(a + 5, b - 5)
                else:
                    parts = [(a + 5, lo_ - 12), (hi_ + 12, b - 5)]
                    line = float(np.mean([cover(*p) for p in parts if p[1] - p[0] > 4] or [0.6]))
                s = 3 * line + min(ha[1] / m.full, 1.0) + min(hb[0] / m.full, 1.0) - off / 5
                if lo < a + 2 or hi > b - 2:
                    s -= 1.5
            else:
                end = 1 if label.t > b else -1
                gap = lo - b if end > 0 else a - hi
                crossed = any(b < t < lo or hi < t < a for t, _ in feet)
                off = min(abs(gap - 6.5 * MM), abs(gap - 3.5 * MM) + 1)
                more = gap - 4.5 * MM  # room for an old number in between
                if off > 6 and not crossed and 0.7 * w.h < more < 230:
                    span = (hi + 2.5 * MM, hi + more) if end < 0 else (lo - more, lo - 2.5 * MM)
                    off = min(off, 3.0) if _old(m, span, label) else off
                line = (
                    (cover(b + 4, b + 26) + cover(a - 26, a - 4)) / 2
                    if gap > 40
                    else (cover(b + 2, b + 14) + cover(a - 14, a - 2)) / 2
                )
                s = 3 * line + min(ha[0] / m.full, 1.0) + min(hb[1] / m.full, 1.0) - off / 5 - 0.4 - 0.5 * crossed
                if b - a > 60:  # then there is a line between them, too
                    s -= 1.5 * (1 - cover(a + 5, b - 5))
            for k in range(i + 1, j):
                h = feet[k][1]
                s -= 0.8 * min(max(h) / m.full, 1.0) + ends[k]
            s += ends[i] + ends[j] - 0.5
            if scale:
                s += max(0.3 * best_value(w, (b - a) / MM / scale)[1], -1.8)
            s += 0.3 * min(np.log(2 * w.sure), 0.0)
            out.append(Fit(s, a, b, label, level))
    return sorted(out, key=lambda f: -f.score)[:4]


def value_of(text: str) -> float | None:
    """The number itself, without tolerance."""
    t = text.split("±")[0].replace(",", ".").strip(".")
    try:
        return float(t) or None
    except ValueError:
        return None


def likely(value: float, drawn: float) -> float:
    """How well a number goes with a length on the drawing. Most agree, some were changed later, but not by much."""
    off, width = abs(value - drawn), 0.1 + 0.0013 * drawn
    changed = np.exp(-2.5 - 2 * abs(np.log(value / drawn))) if 0.68 < value / drawn < 1.48 else np.exp(-9.0)
    return float(np.log(np.exp(-0.5 * (off / width) ** 2) + changed))


def best_value(word: Word, drawn: float) -> tuple:
    """Among the readings of a number the one that goes best with what is drawn, and how good that is."""
    best = None, -12.0
    for text, v in word.readings:
        x = value_of(text)
        for q, price in (
            ((x, 0.0), (x and x / 10, 2.0)) if "." not in text and "," not in text else ((x, 0.0),)
        ):  # the point may be lost
            if q and v - price + likely(q, drawn) > best[1]:
                best = q, v - price + likely(q, drawn)
    return best


def once(space: Space, fits: list) -> list:
    """Every distance is given exactly once, so the numbers of an axis tie its places together and never close a ring. The best ones
    first. What is a clear number and has no place yet may have a worse one, if that ties together what is apart."""
    pairs, used, out = [[], [], []], set(), []

    def ring(k: int, a: float, b: float, near: float) -> bool:
        """Do the numbers so far lead from a to b, if places side by side are the same one?"""
        at = np.array(sorted([0.0, space.size[k], a, b, *itertools.chain.from_iterable(pairs[k])]))
        own = np.r_[0, np.cumsum(np.diff(at) > near)]
        number = lambda c: int(own[np.argmin(np.abs(at - c))])  # noqa: E731
        tied = Lengths.tie(int(own[-1]) + 1, [(number(p), number(q)) for p, q in pairs[k]])
        return tied[number(a)] == tied[number(b)]

    for least in (2.0, 0.6):
        for name, side, f in fits:
            w = f.label.word
            if f.score < least or w.key in used or least < 2 and (w.sure < 0.6 or len(w.text) < 2):
                continue
            (k, a), (_, b) = (space.axis(space.name[name], side in ("left", "right"), t) for t in (f.a, f.b))
            # the paper is uneven: what is clear may tell that two places side by side are not the same
            if not ring(k, a, b, 3.5 if f.score > 2.5 and w.sure > 0.6 else 7.0):
                pairs[k].append((a, b))
                used.add(w.key)
                out.append((name, side, f))
    return out


def dimensions(sheet: Sheet, words: list, space: Space) -> tuple:
    """All dimensions beside the views, as (view, side, fit), and the scale of the sheet."""
    margins = [
        (name, side, Margin(v, side, words)) for name, v in sheet.views.items() for side in ("top", "bottom", "left", "right")
    ]
    ink = [max(m.heads(t, q, -1e3, 1e5)) for _, _, m in margins for t, reach in m.feet for q in m.levels if 4 < reach - q < 24]
    for _, _, m in margins:
        m.full = float(np.clip(0.6 * np.median(ink), 1.5, 12.0)) if ink else 12.0
    scale, chosen = None, []
    for _ in range(2):
        chosen = []
        for group in (("top", "bottom"), ("left", "right")):
            best = None
            for turned in (True, False) if group[0] == "left" else (False,):
                for above in (True, False):
                    if group[0] == "left" and above and not turned:
                        continue
                    fits = []
                    for name, side, m in margins:
                        if side in group:
                            for lab in labels(m, words, turned):
                                fits += [(name, side, f) for f in match(m, lab, above, scale) if f.score > 0.6]
                    fits.sort(key=lambda q: -q[2].score)
                    keep = []
                    for q in fits:
                        f = q[2]
                        if f.score < 2.0 or any(f.label.word.key == o[2].label.word.key for o in keep):
                            continue
                        if any((q[0], q[1]) == (o[0], o[1]) and abs(f.a - o[2].a) < 4 and abs(f.b - o[2].b) < 4 for o in keep):
                            continue
                        keep.append(q)
                    total = sum(q[2].score - 1.5 for q in keep)
                    if best is None or total > best[0]:
                        best = total, fits
            chosen += best[1]
        chosen = once(space, sorted(chosen, key=lambda q: -q[2].score))
        ratio = [(f.b - f.a) / MM / value_of(f.label.word.text) for _, _, f in chosen if value_of(f.label.word.text)]
        if not ratio:
            break
        scale = min((0.5, 1.0, 2.0), key=lambda k: abs(np.log(np.median(ratio) / k)))
    for _, _, f in chosen if scale else ():
        f.value, f.sure = best_value(f.label.word, (f.b - f.a) / MM / scale)
    return chosen, scale


# ---------------------------------------------------------------- letters

# The shapes on docs/letters.png, traced: letter, width, strokes. 1 is the height of a figure; y points up.
LETTERS = """
0 0.6 .30,1.00 .23,.98 .16,.94 .09,.86 .05,.77 .00,.53 .01,.41 .07,.18 .12,.10 .19,.04 .26,.00 .34,.00 .41,.04 .48,.10 .53,.18 .59,.41 .60,.53 .59,.65 .51,.86 .44,.94 .37,.98
0 0.52 .31,.99 .24,1.00 .18,.97 .12,.92 .03,.73 .00,.49 .01,.37 .07,.15 .12,.07 .18,.02 .25,.00 .31,.01 .37,.05 .43,.12 .47,.21 .52,.44 .52,.57 .47,.80 .42,.89 .37,.96
1 0.3 .05,.78 .25,1.00 .25,.00
1 0.12 .06,1.00 .06,.00
1 0.44 .04,.80 .22,1.00 .22,.00 | .04,.00 .40,.00
2 0.58 .02,.79 .10,.92 .23,.99 .38,.98 .51,.89 .57,.75 .55,.59 .50,.52 .02,.00 .58,.00
2 0.6 .02,.73 .07,.87 .12,.93 .25,1.00 .40,.98 .51,.89 .58,.75 .56,.60 .30,.28 .02,.00 .60,.00
3 0.56 .05,.88 .10,.94 .17,.98 .25,1.00 .33,.99 .40,.96 .46,.91 .50,.84 .52,.76 .51,.69 .48,.62 .42,.56 .35,.52 .27,.51 .36,.50 .44,.46 .50,.40 .54,.33 .55,.24 .53,.16 .49,.09 .42,.04 .34,.01 .25,.00 .16,.02 .08,.06 .03,.13
3 0.56 .04,1.00 .52,1.00 .24,.60 .37,.58 .44,.53 .50,.45 .53,.37 .54,.27 .52,.18 .47,.10 .40,.04 .32,.01 .23,.00 .15,.03 .07,.08 .02,.15
4 0.64 .48,.00 .48,1.00 .02,.28 .64,.28
4 0.6 .16,1.00 .04,.36 .60,.36 | .44,.70 .44,.00
5 0.56 .52,1.00 .10,1.00 .05,.54 .19,.63 .29,.64 .39,.60 .48,.53 .53,.44 .55,.32 .53,.21 .48,.11 .40,.04 .30,.00 .19,.01 .10,.06 .02,.14
5 0.56 .10,1.00 .06,.55 .21,.62 .32,.61 .41,.57 .49,.50 .54,.40 .55,.29 .52,.18 .46,.09 .37,.02 .27,.00 .17,.02 .08,.07 .01,.16 | .10,1.00 .54,1.00
6 0.58 .42,.99 .24,.91 .10,.76 .03,.56 .03,.21 .07,.13 .13,.07 .20,.02 .28,.00 .36,.01 .44,.04 .51,.10 .55,.17 .58,.26 .58,.34 .55,.43 .51,.50 .44,.56 .36,.59 .28,.60 .20,.58 .13,.53 .07,.47 .03,.39 .02,.30
6 0.58 .42,1.00 .10,.48 .06,.45 .03,.37 .02,.28 .04,.19 .08,.11 .14,.05 .22,.01 .30,.00 .38,.01 .46,.05 .52,.11 .56,.19 .58,.28 .57,.37 .54,.45 .49,.52 .42,.57 .34,.60 .26,.60 .18,.57 .11,.52 .06,.45
7 0.56 .00,1.00 .56,1.00 .18,.00
7 0.56 .00,1.00 .56,1.00 .20,.00 | .14,.52 .52,.52
8 0.58 .29,.52 .42,.56 .50,.67 .51,.81 .45,.94 .32,1.00 .19,.98 .09,.88 .06,.74 .08,.67 .16,.56 .45,.47 .51,.42 .55,.35 .57,.28 .56,.20 .53,.13 .48,.07 .41,.03 .25,.00 .10,.07 .05,.13 .02,.20 .01,.28 .03,.35 .07,.42 .13,.47
8 0.56 .49,.75 .48,.82 .41,.95 .30,1.00 .17,.97 .09,.86 .07,.79 .07,.71 .13,.58 .17,.53 .30,.50 .41,.55 .48,.68 | .55,.25 .50,.39 .38,.48 .30,.50 .14,.47 .08,.42 .01,.29 .04,.14 .08,.08 .22,.01 .30,.00 .38,.02 .50,.11
9 0.58 .56,.70 .55,.79 .51,.87 .45,.93 .38,.98 .30,1.00 .22,.99 .14,.96 .07,.90 .03,.83 .00,.74 .00,.66 .03,.57 .07,.50 .14,.44 .22,.41 .30,.40 .38,.42 .45,.47 .51,.53 .55,.61 .56,.70 .55,.44 .48,.24 .34,.09 .16,.01
9 0.58 .56,.70 .55,.79 .51,.87 .45,.93 .38,.98 .30,1.00 .22,.99 .14,.96 .07,.90 .03,.83 .00,.74 .00,.66 .03,.57 .07,.50 .14,.44 .22,.41 .30,.40 .38,.42 .45,.47 .51,.53 .55,.61 .56,.70 .40,.00
. 0.12 .09,.05 .06,.09 .03,.05 .06,.01
, 0.14 .09,.08 .08,.00 .02,-.14
Ø 0.8 .76,.50 .72,.68 .66,.76 .51,.86 .42,.88 .25,.84 .11,.72 .07,.64 .04,.45 .11,.28 .17,.21 .33,.13 .42,.12 .51,.14 .66,.24 .72,.32 | .08,.00 .72,1.00
Ø 0.76 .71,.50 .67,.70 .62,.79 .56,.85 .48,.90 .40,.92 .32,.91 .24,.88 .17,.82 .11,.75 .05,.55 .07,.35 .11,.25 .24,.12 .32,.09 .40,.08 .48,.10 .56,.15 .62,.21 .67,.30 | .02,.06 .74,.94
R 0.58 .00,.00 .00,1.00 .30,1.00 .42,.97 .51,.89 .56,.78 .54,.66 .47,.56 .42,.53 .30,.50 .00,.50 | .28,.50 .58,.00
C 0.62 .56,.87 .50,.94 .36,1.00 .22,.97 .10,.85 .06,.76 .01,.55 .03,.34 .06,.24 .16,.08 .22,.03 .36,.00 .44,.02 .56,.13
× 0.42 .00,.18 .42,.62 | .00,.62 .42,.18
± 0.56 .28,.92 .28,.32 | .00,.62 .56,.62 | .00,.08 .56,.08
↧ 0.6 .00,.95 .60,.95 | .30,.95 .30,.05 | .08,.35 .30,.03 .52,.35
D 0.62 .00,.00 .00,1.00 .33,.99 .42,.94 .49,.87 .55,.78 .62,.56 .60,.32 .55,.22 .49,.13 .42,.06 .33,.01 .24,.00
E 0.52 .52,1.00 .00,1.00 .00,.00 .52,.00 | .00,.52 .42,.52
P 0.56 .00,.00 .00,1.00 .28,1.00 .41,.97 .50,.88 .55,.76 .55,.70 .50,.58 .41,.49 .28,.46 .00,.46
H 0.6 .00,.00 .00,1.00 | .60,.00 .60,1.00 | .00,.52 .60,.52
+ 0.56 .28,.92 .28,.32 | .00,.62 .56,.62
"""


class Reader:
    """Reads single letters. It learns from letters that it writes itself, in many hands."""

    H, W = 44, 48  # a window; figures are 28 high in it and stand on row 36

    def __init__(self, seed: int = 1):
        rng = np.random.default_rng(seed)
        shapes = []
        for line in LETTERS.strip().splitlines():
            c, width, rest = line.split(" ", 2)
            shapes.append(
                (c, float(width), [np.array([[float(v) for v in p.split(",")] for p in s.split()]) for s in rest.split("|")])
            )
        self.names = sorted({c for c, *_ in shapes}) + ["?"]
        x, y = [], []
        each = {c: 800 // sum(q[0] == c for q in shapes) for c in self.names if c != "?"}
        for c, width, strokes in shapes:
            for _ in range(each[c]):
                x.append(self._write(width, strokes, rng))
                y.append(self.names.index(c))
        for i in range(1800):  # no letters: halves, pairs, scraps of lines
            c, width, strokes = shapes[int(rng.integers(len(shapes)))]
            if i % 3 == 0 and c in "0689":
                continue  # half of these looks like a 3
            img = self._write(width, strokes, rng, shift=False)
            if i % 3 == 0:
                k = int(rng.integers(16, 33))
                img[:, :k] = 0
            elif i % 3 == 1:
                img = np.zeros_like(img)
                p = np.array([(24, 22)]) + rng.normal(0, 1, (2, 2)) * ((12, 2) if rng.random() < 0.6 else (12, 9))
                cv2.line(
                    img, tuple(int(v) for v in p[0]), tuple(int(v) for v in p[1]), 1.0, int(rng.integers(2, 5)), cv2.LINE_AA
                )
            else:
                d = shapes[int(rng.integers(len(shapes)))]
                apart = 28 * ((width + d[1]) / 2 + rng.uniform(0.2, 0.36))  # as far apart as letters are in a word
                img = np.maximum(
                    np.roll(img, -int(apart / 2), 1), np.roll(self._write(d[1], d[2], rng, shift=False), int(apart / 2), 1)
                )
            on = img > 0.35
            if on.any(axis=1).sum() > 20 and on.any(axis=0).sum() < 12:
                continue  # that is a 1
            x.append(self._center(img))
            y.append(len(self.names) - 1)
        x, y = np.array([self._small(i) for i in x]), np.array(y)
        self.mean = x.mean(axis=0)
        n = 2200
        self.a = rng.normal(0, 1, (x.shape[1], n)) * 0.55 / np.sqrt((x - self.mean).var(axis=0).sum())
        self.b = rng.uniform(-1, 1, n)
        f = self._features(x)
        t = np.eye(len(self.names))[y] * 2 - 1
        self.c = np.linalg.solve(f.T @ f + 0.6 * np.eye(f.shape[1]), f.T @ t)

    def _write(self, width: float, strokes: list, rng, shift: bool = True) -> np.ndarray:
        img = np.zeros((self.H * 2, self.W * 2), np.uint8)
        k = rng.uniform(0.3, 1.4)
        slant, wide, size = rng.uniform(-0.03, 0.32), rng.uniform(0.88, 1.18), 28 * (1 + rng.normal(0, 0.05))
        turn = rng.normal(0, 0.035 * k)
        t = max(int(round(rng.uniform(1.7, 4.2) * 2)), 2)
        for s in strokes:
            p = (
                s
                + rng.normal(0, 0.012 * k, s.shape)
                + np.sin(np.linspace(0, np.pi, len(s)))[:, None] * rng.normal(0, 0.028 * k, 2)
            )
            p = (p - (width / 2, 0.5)) @ np.array([[np.cos(turn), np.sin(turn)], [-np.sin(turn), np.cos(turn)]])
            q = np.c_[self.W / 2 + (p[:, 0] * wide + slant * p[:, 1]) * size, 22 - p[:, 1] * size] * 2
            cv2.polylines(img, [np.round(q * 16).astype(np.int32)], False, 255, t, cv2.LINE_AA, 4)
        img = cv2.resize(img, (self.W, self.H), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
        img = cv2.GaussianBlur(img, (0, 0), float(rng.uniform(0.6, 1.2))) * rng.uniform(0.75, 1.25)
        img += rng.normal(0, 0.07, img.shape)
        if rng.random() < 0.3:  # worn
            r, c = rng.integers(6, 38), rng.integers(8, 40)
            img[max(r - 2, 0) : r + 2, max(c - 2, 0) : c + 2] *= rng.uniform(0, 0.6)
        img = np.clip(img, 0, 1)
        img[img < 0.15] = 0
        return self._center(np.roll(img, int(rng.integers(-1, 2)), 0)) if shift else img

    @staticmethod
    def _center(img: np.ndarray) -> np.ndarray:
        n = np.flatnonzero((img > 0.35).any(axis=0))
        return np.roll(img, 24 - int(round((n[0] + n[-1]) / 2)), 1) if len(n) else img

    def _small(self, img: np.ndarray) -> np.ndarray:
        s = cv2.resize(
            cv2.GaussianBlur(np.clip(img, 0, 1).astype(np.float32), (0, 0), 1.0),
            (self.W // 2, self.H // 2),
            interpolation=cv2.INTER_AREA,
        )
        return np.r_[s.ravel(), 1.5 * s.sum(axis=0) / 11, 1.5 * s.sum(axis=1) / 11]

    def _features(self, x: np.ndarray) -> np.ndarray:
        d = x - self.mean
        return np.c_[np.tanh(d @ self.a * 3 + self.b), d, np.ones(len(d))]

    def ask(self, windows: list) -> np.ndarray:
        """Log-probabilities of all letters for windows."""
        s = self._features(np.array([self._small(self._center(w)) for w in windows])) @ self.c * 4.0
        s -= s.max(axis=1, keepdims=True)
        p = np.exp(s)
        return np.log(p / p.sum(axis=1, keepdims=True) + 1e-9)


class Word:
    """A piece of text: middle, size and direction on the sheet, what it says, how sure that is, and whether it is crossed out."""

    def __init__(self, x: float, y: float, w: float, h: float, up: bool, text: str, sure: float, struck: bool):
        self.x, self.y, self.w, self.h, self.up, self.text, self.sure, self.struck = x, y, w, h, up, text, sure, struck
        self.readings = [(text, 0.0)]  # with what they lose against the best one
        self.far = 0  # 1: DEEP belongs to it
        self.others, self.key = [], (x, y)  # what it may be without its first or its last piece: words with the same key

    def mix(self, other: Word) -> None:
        """The same word, seen in another way: each look has as much weight as it is sure."""
        like, name = {}, {}
        for w in (self, other):
            for text, v in w.readings:
                t = text.replace(",", ".")
                name.setdefault(t, text)
                like[t] = like.get(t, 0.0) + w.sure * np.exp(v)
        top = max(like.values())
        self.readings = sorted(((name[t], float(np.log(p / top))) for t, p in like.items()), key=lambda r: -r[1])[:16]
        self.text, self.sure = self.readings[0][0], max(self.sure, other.sure)

    def __repr__(self) -> str:
        return f"{self.text}{'^' if self.up else ''}{'/' if self.struck else ''}({self.x:.0f},{self.y:.0f} {self.sure:.2f})"


def _window(a: np.ndarray, part: np.ndarray, x0: int, y0: int, mid: float, base: float, size: float) -> np.ndarray:
    """A piece of writing as the reader wants it. `part`: which pixels belong to it, from (x0, y0) on."""
    k = 28.0 / size
    h, w = part.shape
    img = np.where(cv2.dilate(part, np.ones((3, 3), np.uint8)) > 0, a[y0 : y0 + h, x0 : x0 + w], 0).astype(np.float32)
    m = np.float32([[k, 0, 24 - k * (mid - x0)], [0, k, 36 - k * (base - y0)]])
    return np.clip(cv2.warpAffine(img, m, (Reader.W, Reader.H), flags=cv2.INTER_LINEAR), 0, 1)


def _cut(a, rest, lab, i: int, box, reader: Reader) -> bool:
    """Cut a wide piece in two if that makes figures of it."""
    x, y, w, h = (int(v) for v in box[:4])
    part = np.pad((lab[y : y + h, x : x + w] == i).astype(np.uint8), 3)
    if x < 3 or y < 3 or y + h + 3 > a.shape[0] or x + w + 3 > a.shape[1]:
        return False
    row, col = np.mgrid[0 : h + 6, 0 : w + 6]
    cuts, windows = [], []
    for lean in (0.0, 0.14, 0.27):
        for c in range(int(0.12 * w) + 3, int(0.88 * w) + 4, 2):
            left = col < c + lean * ((h + 6) / 2 - row)
            two = [part * left, part * ~left]
            at = [np.flatnonzero(p.any(axis=0)) for p in two]
            if min(len(q) for q in at) < 3:
                continue
            cuts.append(left)
            windows += [_window(a, p, x - 3, y - 3, x - 3 + (q[0] + q[-1] + 1) / 2, y + h, h) for p, q in zip(two, at)]
    if not cuts:
        return False
    whole = _window(a, part, x - 3, y - 3, x + w / 2, y + h, h)
    p = reader.ask([*windows, whole])
    figures = [k for k, c in enumerate(reader.names) if c not in "?.,"]  # a plus without its bar below is one, too
    best = p[:-1, figures].max(axis=1).reshape(-1, 2).sum(axis=1)
    j = int(np.argmax(best))
    if best[j] < -2.0 or best[j] < p[-1, : len(reader.names) - 1].max() + (1.0 if w < 1.1 * h else -0.6):
        return False
    left = cuts[j]
    side = left.astype(np.uint8)
    seam = (cv2.dilate(side, np.ones((1, 3), np.uint8)) != cv2.erode(side, np.ones((1, 3), np.uint8))) & (part > 0)
    rest[y - 3 : y + h + 3, x - 3 : x + w + 3][seam] = 0
    return True


def writing(ink: np.ndarray, reader: Reader) -> list:
    """All words on the sheet. Where the ink is worn a second look with a lower threshold sees more."""
    out = []
    for up in (False, True):
        first = words(ink, reader, up)
        for w in words(ink, reader, up, 0.2):
            under = [
                o
                for o in first
                if abs(o.x - w.x) < (o.h if up else o.w) / 2
                and abs(o.y - w.y) < (o.w if up else o.h) / 2
                or abs(o.x - w.x) < (w.h if up else w.w) / 2
                and abs(o.y - w.y) < (w.w if up else w.h) / 2
            ]
            size = max((len(o.text) for o in under), default=0)
            if (
                w.sure > 0.5
                and not w.struck
                and len(w.text) > 1
                and (len(w.text) > size or len(w.text) == size and w.sure > max(o.sure for o in under) + 0.1)
            ):
                first = [o for o in first if o not in under] + [w]
        # Where figures touch a line, or each other, a higher threshold sees more. Both looks together decide.
        for w in words(ink, reader, up, 0.5):
            for o in first:
                if o.sure < 0.9 and abs(o.x - w.x) < 6 and abs(o.y - w.y) < 6 and abs(o.w - w.w) < 14:
                    o.mix(w)
        out += first
    return out


def words(ink: np.ndarray, reader: Reader, up: bool, least: float = 0.33) -> list:
    """All words that are written along the rows, or, with `up`, from below to above."""
    a = np.rot90(ink, -1) if up else ink
    b = (a > least).astype(np.uint8)
    long = np.zeros_like(b)
    for k in ((1, 40), (40, 1)):  # no letter is so wide or so tall
        fat = cv2.dilate(b, np.ones((1, 3) if k[0] > 1 else (3, 1), np.uint8))
        long |= cv2.morphologyEx(fat, cv2.MORPH_OPEN, np.ones(k, np.uint8))
    rest = b & (1 - long)
    n, lab, st, mid = cv2.connectedComponentsWithStats(rest, connectivity=8)
    for _ in range(2):  # figures that touch are cut where both sides look most like figures
        wide = [
            i
            for i in range(1, n)
            if 31 < st[i][2] < 75 and 20 <= st[i][3] <= 40 and 120 < st[i][4] < 0.55 * st[i][2] * st[i][3]
        ]
        if not any([_cut(a, rest, lab, i, st[i], reader) for i in wide]):
            break
        n, lab, st, mid = cv2.connectedComponentsWithStats(rest, connectivity=8)
    good = [
        i
        for i in range(1, n)
        if st[i][4] >= 9 and st[i][2] < 75 and st[i][3] < 44 and not (min(st[i][2:4]) < 3 and max(st[i][2:4]) > 5)
    ]
    tall = [i for i in good if 20 <= st[i][3] <= 41 and st[i][2] <= 36 and st[i][4] > 24]
    rows, used = [], set()
    order = sorted(tall, key=lambda i: st[i][0])
    left = {i: st[i][0] for i in good}
    for i in order:  # chains of figures side by side
        if i in used:
            continue
        chain = [i]
        used.add(i)
        while True:
            x1 = st[chain[-1]][0] + st[chain[-1]][2]
            y0, y1 = (float(np.median([st[q][1] + e * st[q][3] for q in chain])) for e in (0, 1))
            best = None
            for j in order:
                if j in used or left[j] < st[chain[-1]][0]:
                    continue
                if left[j] - x1 > 34:
                    break
                if abs(st[j][1] + st[j][3] - y1) < 8 and abs(st[j][1] - y0) < 9 and (best is None or left[j] < left[best]):
                    best = j
            if best is None:
                break
            chain.append(best)
            used.add(best)
        rows.append(chain)
    out = []
    for chain in rows:
        base = float(np.median([st[i][1] + st[i][3] for i in chain]))
        size = float(np.median([st[i][3] for i in chain]))
        x0, x1 = min(st[i][0] for i in chain), max(st[i][0] + st[i][2] for i in chain)
        more = [
            i
            for i in good
            if i not in chain
            and st[i][3] < 1.3 * size
            and x0 - 34 < mid[i][0] < x1 + 34
            and base - 1.15 * size < mid[i][1] < base + 0.32 * size
        ]
        # the end of a dimension line, an arrow or a speck at half height is no letter
        more = [
            i
            for i in more
            if not (
                0.22 * size < base - mid[i][1] < 0.85 * size
                and ((st[i][3] <= 9 and st[i][2] >= 1.6 * st[i][3]) or max(st[i][2], st[i][3]) <= 7)
            )
        ]
        more = [i for i in more if not (mid[i][1] > base + 1 and st[i][3] <= 7 and st[i][2] >= 14)]  # underlined
        parts = sorted([*chain, *more], key=lambda i: mid[i][0])
        # split where the gap is wide
        run, runs = [parts[0]], []
        edge = st[parts[0]][0] + st[parts[0]][2]
        for i in parts[1:]:
            if st[i][0] - edge > 0.8 * size:
                runs.append(run)
                run = []
            run.append(i)
            edge = max(edge, st[i][0] + st[i][2])
        runs.append(run)
        for run in runs:
            w = _read(a, lab, st, run, base, size, reader)
            if not w:
                continue
            y, top = float(base - size / 2), w[0][1]
            struck = _struck(b, w[0][3], w[0][4], y, size, len(run) == 1)
            ends = {}
            for text, v, sure, r0, r1 in w:
                ends.setdefault((r0, r1), []).append((text, v - top, sure))
            here = []
            for (r0, r1), r in ends.items():
                x = float(r0 + r1) / 2
                at = (y, float(ink.shape[0] - 1 - x)) if up else (x, y)  # back to the sheet
                here.append(Word(*at, float(r1 - r0), size, up, r[0][0], r[0][2], struck))
                here[-1].readings = [(text, v) for text, v, _ in r]
            out.append(here[0])
            out[-1].readings = [(text, v - top) for text, v, *_ in w]
            out[-1].others = [q for q in here[1:] if q.readings[0][1] > -5 and not struck]
            for q in out[-1].others:
                q.key = out[-1].key
    return out


def _struck(b: np.ndarray, x0: float, x1: float, y: float, size: float, one: bool) -> bool:
    """Does one line run through the whole word, through the gaps between the letters, too?"""
    if x1 - x0 < 0.9 * size:
        return False
    # the line of a single figure hangs together with it, and makes it wider than any figure is
    return any(_through(b, int(x0) - more, int(x1) + more, y, size) for more in ((3, -2) if one else (3,)))


def _through(b: np.ndarray, x0: int, x1: int, y: float, size: float) -> bool:
    x = np.arange(x0, x1 + 1)
    top = int(y - 0.4 * size)
    if x0 < 0 or x1 >= b.shape[1] or top < 0:
        return False
    part = cv2.dilate(b[top : int(y + 0.4 * size) + 1, x[0] : x[-1] + 1], np.ones((3, 1), np.uint8))
    n, m = part.shape
    for r0 in range(2, n - 2):
        for r1 in range(max(r0 - 7, 2), min(r0 + 8, n - 2)):
            if part[np.round(np.linspace(r0, r1, m)).astype(int), np.arange(m)].mean() > 0.95:
                return True
    return False


def _read(a, lab, st, run: list, base: float, size: float, reader: Reader):
    """The best way to put the pieces of a word together to letters."""
    run = run[:40]
    groups, windows = [], []
    for i in range(len(run)):
        edge = 0.0
        for j in range(i, min(i + 4, len(run))):
            g = run[i : j + 1]
            x0, x1 = min(st[q][0] for q in g), max(st[q][0] + st[q][2] for q in g)
            if j > i and (x1 - x0 > 1.35 * size or st[run[j]][0] - edge > 0.1 * size):
                break  # too wide, or a clear gap: not one letter
            edge = max(edge, st[run[j]][0] + st[run[j]][2]) if j > i else x1
            r0, r1, c0, c1 = int(max(base - 1.6 * size, 0)), int(base + 0.6 * size), int(max(x0 - 3, 0)), int(x1 + 4)
            part = np.isin(lab[r0:r1, c0:c1], g).astype(np.uint8)
            windows.append(_window(a, part, c0, r0, (x0 + x1) / 2, base, size))
            groups.append((i, j))
    if not windows:
        return []
    p = reader.ask(windows)
    figures = _join(run, groups, p, st, reader.names, NUMBER, (1, 3, 4, 8, 13, 14, 16, 20))
    letters = _join(run, groups, p, st, reader.names, DEEP, (4,))
    if letters and letters[0][2] > 0.5:
        return letters[:1]
    return figures


FIGURE = "0123456789"
# what may follow what: state -> letters -> state
NUMBER = {
    0: {FIGURE: 1, "ØRC": 2},
    1: {FIGURE: 1, "×": 9, ".,": 5, "±": 6},
    2: {FIGURE: 4},
    3: {"±": 6, "H": 10, "↧×": 7},
    4: {FIGURE: 4, ".,": 5, "H": 10, "↧×": 7},
    5: {"05": 3},  # all sizes are multiples of half a millimetre
    6: {"0": 11},
    7: {FIGURE: 14},
    8: {},
    9: {"ØRC": 2},
    10: {"78": 8},
    11: {".,": 12},
    12: {FIGURE: 13},
    13: {FIGURE: 13},
    14: {FIGURE: 14, ".,": 15, "D": 17},
    15: {"05": 16},
    16: {"D": 17},
    17: {"E": 18},
    18: {"E": 19},
    19: {"P": 20},
    20: {},
}
DEEP = {0: {"D": 1}, 1: {"E": 2}, 2: {"E": 3}, 3: {"P": 4}, 4: {}}


def _join(run: list, groups: list, p: np.ndarray, st, names: list, rules: dict, ends: tuple, keep: int = 16) -> list:
    """The most probable words that keep to the rules, the best first: (text, log-probability, sureness of a letter, from, to).
    Pieces that are no letters may be left out, at a price."""
    steps = {q: [(names.index(c), c, t) for cs, t in to.items() for c in cs if c in names] for q, to in rules.items()}
    best = [{} for _ in range(len(run) + 1)]  # up to here: state -> text -> score, first and last piece, letters
    best[0][0] = {"": (0.0, None, None, 0)}

    def add(at: int, state: int, text: str, entry: tuple) -> None:
        here = best[at].setdefault(state, {})
        if text not in here or here[text][0] < entry[0]:
            here[text] = entry

    small = [max(st[i][2:4]) < 13 for i in run]  # before and after a word these are bits of arrows or dirt
    for i in range(len(run)):
        if all(small[: i + 1]):
            add(i + 1, 0, "", (-0.2 * (i + 1), None, None, 0))
    for (i, j), q in sorted(zip(groups, p), key=lambda t: t[0]):
        dot = 1.0 if 0 < i < len(run) - 1 and st[run[i]][4] > 15 and max(st[run[i]][2:4]) < 13 else 0.3  # others may be dirt
        like = max(float(np.exp(v)) * (dot if c in ".," else 1.0) for v, c in zip(q, names) if c != "?")
        for state, entries in best[i].items():
            for text, (v, first, last, n) in sorted(entries.items(), key=lambda e: -e[1][0])[:keep]:
                if i == j:  # a clear letter is not left out, nor something as large as one
                    more = 0.6 if st[run[i]][3] > 22 and st[run[i]][4] > 100 else 0.0
                    add(j + 1, state, text, (v - 0.4 - 4.0 * like - more, first, last, n))
                for k, c, t in steps[state]:
                    if q[k] > -7:
                        add(j + 1, t, text + c, (v + float(q[k]) - 0.12 * (j - i), i if first is None else first, j, n + 1))
    out = {}
    for m in range(len(run), 0, -1):
        for state in ends:
            for text, (v, first, last, n) in best[m].get(state, {}).items():
                t, v = text.replace("DEEP", "") or "DEEP", v - 0.2 * (len(run) - m)
                if n and (t not in out or out[t][0] < v):
                    out[t] = v, first, last, n
        if not small[m - 1]:
            break
    r = []
    for t, (v, first, last, n) in sorted(out.items(), key=lambda e: -e[1][0])[:keep]:
        ids = run[first : last + 1]
        r.append((t, v, float(np.exp(v / n)), min(st[q][0] for q in ids), max(st[q][0] + st[q][2] for q in ids)))
    return r


# ---------------------------------------------------------------- round things, and notes with an arrow


def along(img: np.ndarray, x: np.ndarray, y: np.ndarray, slack: int = 1) -> np.ndarray:
    """The darkest ink within `slack` pixels of points."""
    if x.max() < 0 or y.max() < 0 or x.min() > img.shape[1] - 1 or y.min() > img.shape[0] - 1:
        return np.zeros(x.shape, np.float32)
    if slack:
        img = cv2.dilate(
            img[int(max(y.min() - 4, 0)) : int(y.max() + 5), int(max(x.min() - 4, 0)) : int(x.max() + 5)],
            np.ones((2 * slack + 1,) * 2, np.uint8),
        )
        x, y = x - int(max(x.min() - 4, 0)), y - int(max(y.min() - 4, 0))
    return cv2.remap(
        img, x.astype(np.float32).reshape(1, -1), y.astype(np.float32).reshape(1, -1), cv2.INTER_LINEAR, borderValue=0
    )[0]


def covered(img: np.ndarray, a, b) -> float:
    """How much of the way from a to b has ink on it."""
    n = max(int(np.hypot(b[0] - a[0], b[1] - a[1])), 2)
    return float((along(img, np.linspace(a[0], b[0], n), np.linspace(a[1], b[1], n)) > 0.3).mean())


def first_angle(ink: np.ndarray) -> bool:
    """The symbol in the title block: in the first angle the two circles are to the right of the cone."""
    t = np.linspace(0, 2 * np.pi, 120)
    y = FRAME[1] - 13.5
    score = []
    for x in (FRAME[0] - 43, FRAME[0] - 59):
        best = 0.0
        for dx in range(-5, 6):
            for dy in range(-5, 6):
                cx, cy = PAD + x * MM + dx, PAD + y * MM + dy
                best = max(
                    best,
                    sum(
                        float((along(ink, cx + r * MM * np.cos(t), cy + r * MM * np.sin(t), 0) > 0.3).mean())
                        for r in (2.2, 4.4)
                    ),
                )
        score.append(best)
    return score[0] > score[1]


# ---------------------------------------------------------------- from the views to the axes of the part

# name of a view: axis to the right and its sign, axis down the paper and its sign
ALONG = {
    "front": ((0, 1), (1, -1)),
    "top": ((0, 1), (2, 1)),
    "bottom": ((0, 1), (2, -1)),
    "right": ((2, -1), (1, -1)),
    "left": ((2, 1), (1, -1)),
}


class Space:
    """The views together. Lengths along the axes are in pixels of the drawing as it was made; the numbers on it come later."""

    def __init__(self, sheet: Sheet):
        v, b = sheet.views, sheet.boxes
        first = first_angle(sheet.ink)
        self.view = {  # first or third angle decides which side of the part a view shows
            "front": v["front"],
            "top" if (b["second"][1] < b["front"][1]) != first else "bottom": v["second"],
            "right" if (b["third"][0] > b["front"][0]) != first else "left": v["third"],
        }
        self.name = dict(zip(("front", "second", "third"), self.view))
        both = [[], [], []]
        for n, w in self.view.items():
            for (k, _), size in zip(ALONG[n], (w.w, w.h)):
                both[k].append(size)
        self.size = [float(np.mean(q)) for q in both]
        self.nodes = [[], [], []]

    def axis(self, name: str, upright: bool, t: float) -> tuple:
        """From a place in a view, along the paper, to an axis and a place there."""
        (k, sign), size = ALONG[name][upright], (self.view[name].h if upright else self.view[name].w)
        t = t * self.size[k] / size
        return k, t if sign > 0 else self.size[k] - t

    def paper(self, name: str, upright: bool, c: float) -> float:
        """The other way round; the result counts from the corner of the view."""
        (k, sign), size = ALONG[name][upright], (self.view[name].h if upright else self.view[name].w)
        return (c if sign > 0 else self.size[k] - c) * size / self.size[k]

    def normal(self, name: str) -> int:
        return 3 - ALONG[name][0][0] - ALONG[name][1][0]

    def node(self, k: int, c: float, new: bool = True) -> int | None:
        """The number of the node at a place on an axis."""
        near = [i for i, q in enumerate(self.nodes[k]) if abs(q - c) < 7]
        if near:
            return min(near, key=lambda i: abs(self.nodes[k][i] - c))
        if not new:
            return None
        self.nodes[k].append(c)
        return len(self.nodes[k]) - 1


class Lengths:
    """What the numbers say: distances between nodes, axis by axis."""

    def __init__(self, space: Space, dims: list):
        self.space = space
        self.links = [[], [], []]  # node, node, real distance from the first to the second
        ends = [[(0.0, None), (q, None)] for q in space.size]  # where a number ends: the place, and beside which view
        values = [[], [], []]
        for name, side, f in dims:
            if f.value:
                q = [space.axis(space.name[name], side in ("left", "right"), t) for t in (f.a, f.b)]
                k = q[0][0]
                ends[k] += [(c, (name, side)) for c in sorted((q[0][1], q[1][1]))]
                values[k].append(f.value)
        for k in range(3):
            # What belongs together is one node. On uneven paper its places may differ, and other nodes are not far away. But
            # numbers never lead from a node to itself, and beside one view it has one extension line.
            n = len(ends[k])
            node, tied = list(range(n)), self.tie(n, [(i, i + 1) for i in range(2, n, 2)])
            for d, i, j in sorted((abs(ends[k][i][0] - ends[k][j][0]), i, j) for i, j in itertools.combinations(range(n), 2)):
                if d > 12:
                    break
                one, two = ([ends[k][m] for m in range(n) if node[m] == node[q]] for q in (i, j))
                beside = [abs(a - b) for a, s in one for b, r in two if s and s == r]
                same_line = bool(beside) and max(beside) < 1.5
                if node[i] == node[j] or tied[i] == tied[j] and not same_line or beside and not same_line or d > 7 and beside:
                    continue
                node, tied = self.join(node, i, j), self.join(tied, i, j)
            groups = {g: float(np.median([c for (c, _), h in zip(ends[k], node) if h == g])) for g in node}
            order = sorted(groups, key=groups.get)
            space.nodes[k] = [groups[g] for g in order]
            own = [order.index(g) for g in node]
            self.links[k] = [(own[2 * m + 2], own[2 * m + 3], v) for m, v in enumerate(values[k])]

    @staticmethod
    def join(g: list, a: int, b: int) -> list:
        return [g[a] if q == g[b] else q for q in g]

    @staticmethod
    def tie(n: int, pairs: list) -> list:
        """For every one of n things the number of the group that the pairs tie it to."""
        g = list(range(n))
        for a, b in pairs:
            g = Lengths.join(g, a, b)
        return g

    def groups(self, k: int) -> list:
        """For every node of an axis the number of the group that the lengths tie it to."""
        return self.tie(len(self.space.nodes[k]), [(a, b) for a, b, _ in self.links[k]])

    def real(self, k: int) -> list:
        """Real places of the nodes of an axis, None where the numbers do not say."""
        at = [None] * len(self.space.nodes[k])
        at[int(np.argmin(self.space.nodes[k]))] = 0.0
        again = True
        while again:
            again = False
            for a, b, d in self.links[k]:
                if at[a] is not None and at[b] is None:
                    at[b] = at[a] + d
                    again = True
                elif at[b] is not None and at[a] is None:
                    at[a] = at[b] - d
                    again = True
        return at


# ---------------------------------------------------------------- circles, round corners, slopes


class Ring:
    """A circle in a view: the nodes of its centre, its radius in pixels."""

    def __init__(self, view: str, at: tuple, centre: tuple, r: float, share: float):
        self.view, self.at, self.centre, self.r, self.share = view, at, centre, r, share


def _polar(img: np.ndarray, x: float, y: float, r: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Ink around a point: a row for every angle (counted from the right, downwards), a column for every radius."""
    c, s = np.cos(t)[:, None], np.sin(t)[:, None]
    return cv2.remap(
        img, (x + OUT + c * r).astype(np.float32), (y + OUT + s * r).astype(np.float32), cv2.INTER_LINEAR, borderValue=0
    )


def _middle(w: np.ndarray, r: np.ndarray) -> np.ndarray:
    """The middle of the line in every row."""
    near = np.abs(r[None] - r[np.argmax(w, axis=1)][:, None]) < 3.2
    w = np.clip(w - 0.15, 0, 1) * near
    return (w * r).sum(axis=1) / np.maximum(w.sum(axis=1), 1e-6)


def circles(space: Space, scale: float) -> list:
    """All circles whose centres are where the numbers say that something is."""
    t = np.linspace(0, 2 * np.pi, 180, endpoint=False)
    found = []
    for name, v in space.view.items():
        (ka, _), (kb, _) = ALONG[name]
        for i, a in enumerate(space.nodes[ka]):
            for j, b in enumerate(space.nodes[kb]):
                x, y = space.paper(name, False, a), space.paper(name, True, b)
                top = min(x, y, v.w - x, v.h - y) + 4
                if top < 1.5 * MM * scale:
                    continue
                r = np.arange(6.0, top)
                p = _polar(v.ink, x, y, r, t) > 0.3
                share = cv2.dilate(p.astype(np.uint8), np.ones((1, 7), np.uint8)).mean(axis=0)
                for q in np.flatnonzero(share > 0.62):
                    # a circle through the ink near this radius
                    cx, cy, cr = x, y, float(r[q])
                    for _ in range(3):
                        rr = np.arange(cr - 4, cr + 4.5, 0.5)
                        w = _polar(v.ink, cx, cy, rr, t)
                        on = w.max(axis=1) > 0.3
                        if on.sum() < 90:
                            break
                        e = _middle(w[on], rr)
                        m = np.c_[np.cos(t[on]), np.sin(t[on]), np.ones(on.sum())]
                        dx, dy, cr = np.linalg.lstsq(m, e, rcond=None)[0]
                        cx, cy = cx + dx, cy + dy
                    on = _polar(v.ink, cx, cy, np.arange(cr - 1, cr + 1.5, 0.5), t).max(axis=1) > 0.3
                    beside = _polar(v.ink, cx, cy, np.array([cr - 6.0, cr + 6.0]), t) > 0.3
                    off = np.abs((t + np.pi / 4) % (np.pi / 2) - np.pi / 4) * cr > 9  # not beside the centre lines
                    if not off.any():
                        continue
                    good, clear = (
                        on.mean(),
                        (on & ~beside.any(axis=1))[off].mean(),
                    )  # other lines run through the ring, not along it
                    if np.hypot(cx - x, cy - y) < 9 and cr > 1.2 * MM * scale:
                        sure = clear > 0.54 and clear > 0.8 * good - 0.1
                        if sure or clear > 0.44 and good > 0.78:  # the weak ones count if a note is about them
                            found.append(Ring(name, (i, j), (float(cx), float(cy)), float(cr), float(good) - (not sure)))
                            found[-1].off = np.hypot(cx - x, cy - y)
    found.sort(key=lambda c: (-round(c.share, 1), c.off))
    out = []
    for c in found:
        if not any(
            c.view == d.view and np.hypot(c.centre[0] - d.centre[0], c.centre[1] - d.centre[1]) < 9 and abs(c.r - d.r) < 7
            for d in out
        ):
            # what cuts through a better one is made of its pieces
            if (
                c.share > 0.85
                or c.share < 0
                or not any(
                    c.view == d.view and 9 < np.hypot(c.centre[0] - d.centre[0], c.centre[1] - d.centre[1]) < c.r + d.r - 4
                    for d in out
                    if d.share > 0.9
                )
            ):
                out.append(c)
    return out


class Corner:
    """A corner of an outline that is round (one length, the radius) or cut off (two lengths along the paper, across and down).
    `centre` is that of the arc, or the middle of the cut."""

    def __init__(self, view: str, at: tuple, way: tuple, legs: tuple, round_: bool, share: float, centre: tuple):
        self.view, self.at, self.way, self.legs, self.round, self.share, self.centre = (
            view,
            at,
            way,
            legs,
            round_,
            share,
            centre,
        )
        self.node_legs = False  # a cut from one node to another
        self.free = 0.0


def _clear(
    img: np.ndarray, x: np.ndarray, y: np.ndarray, nx: np.ndarray, ny: np.ndarray, far: np.ndarray, wide: bool = False
) -> tuple:
    """For courses of points (rows) with their normals: how much of each is on ink, and how much with paper on both sides. The
    normals point to the sharp corner. Extension lines may run through that, so where it is not `far` that side does not count."""
    at = lambda d: (
        cv2.remap(
            img, (x + d * nx + OUT).astype(np.float32), (y + d * ny + OUT).astype(np.float32), cv2.INTER_LINEAR, borderValue=0
        )
        > 0.3
    )  # noqa: E731
    on = at(-0.7) | at(0.7)
    if wide:
        on |= at(-2.0) | at(2.0) | at(-3.4) | at(3.4)
    side = 9.5 if wide else 6.5
    return on.mean(axis=1), (on & ~at(-side) & ~(at(side) & far)).mean(axis=1)


def corners(space: Space, scale: float, rings: list) -> list:
    """What may be round or cut corners at the crossings of nodes. The notes on the drawing tell which of them are."""
    out = []

    def add(name, at, way, x, y, legs, is_round, on, free) -> None:
        q = np.flatnonzero((on + free > (on + free).max() - 0.03) & (on > 0.68) & (free > 0.5))
        if not len(q):
            return
        m = q[len(q) // 2]
        leg, c = legs[m], np.array([x + way[0] * legs[m][0], y + way[1] * legs[m][1]])
        if not is_round:
            c = np.array([x + way[0] * leg[0] / 2, y + way[1] * leg[1] / 2])
        else:  # the circle through the ink
            r = leg[0]
            t = np.radians(np.linspace(6, 84, 60))
            d = np.c_[-way[0] * np.cos(t), -way[1] * np.sin(t)]
            for _ in range(6):
                rr = np.arange(-5, 5.5, 0.5)
                p = c + d[:, None] * (r + rr[None, :, None])
                w = cv2.remap(
                    space.view[name].ink,
                    (p[..., 0] + OUT).astype(np.float32),
                    (p[..., 1] + OUT).astype(np.float32),
                    cv2.INTER_LINEAR,
                    borderValue=0,
                )
                good = w.max(axis=1) > 0.3
                a = np.r_[np.c_[d, np.ones(len(d))][good], np.eye(3) * 0.3]
                dx, dy, dr = np.linalg.lstsq(a, np.r_[_middle(w[good], rr), 0, 0, 0], rcond=None)[0]
                c, r = c + (dx, dy), r + dr
            leg = (float(r),) * 2
        out.append(Corner(name, at, way, leg, is_round, float(on[m]), (float(c[0]), float(c[1]))))
        out[-1].free = float(free[m])

    for name, v in space.view.items():
        (ka, _), (kb, _) = ALONG[name]
        middle = [{c.at[q] for c in rings if c.view == name} for q in (0, 1)]  # there are no edges through the middle of a hole
        for q, k in enumerate(
            (ka, kb)
        ):  # seen from the side there may be one, but it is not that one if there is another close by
            centres = {c.at[e] for c in rings for e in (0, 1) if ALONG[c.view][e][0] == k}
            faces = [v for i, v in enumerate(space.nodes[k]) if i not in centres]
            middle[q] |= {i for i in centres if any(abs(space.nodes[k][i] - v) < 12 for v in faces)}
        xs = [(i, space.paper(name, False, a)) for i, a in enumerate(space.nodes[ka]) if i not in middle[0]]
        ys = [(j, space.paper(name, True, b)) for j, b in enumerate(space.nodes[kb]) if j not in middle[1]]
        w = np.radians(np.linspace(8, 82, 40))[None]
        u = np.linspace(0.04, 0.96, 40)[None]
        for (i, x), (j, y) in itertools.product(xs, ys):
            for sx, sy in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
                room = min(v.w - x if sx > 0 else x, v.h - y if sy > 0 else y)
                r = np.arange(3.0 * MM * scale, min(room, 32 * MM * scale) + 3, 1.0)[:, None]
                if len(r):
                    on, free = _clear(
                        v.ink,
                        x + sx * r * (1 - np.cos(w)),
                        y + sy * r * (1 - np.sin(w)),
                        -sx * np.cos(w),
                        -sy * np.sin(w),
                        np.minimum(r * (1 - np.cos(w)), r * (1 - np.sin(w))) > 10,
                    )
                    add(name, (i, j), (sx, sy), x, y, [(q,) * 2 for q in r[:, 0]], True, on, free)
                e = np.arange(1.5 * MM * scale, min(room, 9 * MM * scale) + 3, 1.0)[:, None]
                if len(e):  # cut off at 45 degrees
                    n = np.full((1, 40), np.sqrt(0.5))
                    on, free = _clear(
                        v.ink, x + sx * e * (1 - u), y + sy * e * u, -sx * n, -sy * n, np.minimum(e * u, e * (1 - u)) > 10
                    )
                    add(name, (i, j), (sx, sy), x, y, [(q,) * 2 for q in e[:, 0]], False, on, free)
                legs = [
                    (abs(a - x), abs(b - y))
                    for _, a in xs
                    for _, b in ys
                    if min((a - x) * sx, (b - y) * sy) > max(2.2 * MM * scale, 0.14 * max(abs(a - x), abs(b - y)))
                ]
                if legs:  # from one node to another
                    p = np.array(legs)
                    m = np.hypot(p[:, 0], p[:, 1])[:, None]
                    on, free = _clear(
                        v.ink,
                        x + sx * p[:, :1] * (1 - u),
                        y + sy * p[:, 1:] * u,
                        -sx * p[:, 1:] / m * np.ones((1, 40)),
                        -sy * p[:, :1] / m * np.ones((1, 40)),
                        np.minimum(p[:, :1] * (1 - u), p[:, 1:] * u) > 10,
                        True,
                    )
                    for q in np.flatnonzero((on > 0.9) & (free > 0.65)):
                        out.append(
                            Corner(
                                name,
                                (i, j),
                                (sx, sy),
                                legs[q],
                                False,
                                float(on[q]),
                                (x + sx * legs[q][0] / 2, y + sy * legs[q][1] / 2),
                            )
                        )
                        out[-1].node_legs = True
    on = [beyond(space, c) if not c.round else 0.0 for c in out]  # one cut, two corners that it may belong to
    return [
        c
        for c, v in zip(out, on)
        if c.round
        or not any(
            w > v + 0.5
            and not d.round
            and d.view == c.view
            and d.way == (-c.way[0], -c.way[1])
            and np.hypot(d.centre[0] - c.centre[0], d.centre[1] - c.centre[1]) < 8
            for d, w in zip(out, on)
        )
    ]


def beyond(space: Space, c: Corner) -> float:
    """A corner that is cut off: do its two edges go on, away from the sharp corner? 0 to 2."""
    v, total = space.view[c.view], 0.0
    x, y = (space.paper(c.view, bool(q), space.nodes[ALONG[c.view][q][0]][c.at[q]]) for q in (0, 1))
    for down, at, start, way in (
        (False, y, x + c.way[0] * c.legs[0], c.way[0]),
        (True, x, y + c.way[1] * c.legs[1], c.way[1]),
    ):
        wide = strip(v, down, at)[1]
        lo, hi = sorted((start + way * 5, start + way * 28))
        z = wide[max(int(lo), 0) : max(int(hi), 0)]
        total += float((z > 0.4).mean()) if len(z) else 0.0
    return total


# ---------------------------------------------------------------- notes


class Note:
    """Ø, R or C with its number, how many there are, how deep, and what its arrow points to."""

    def __init__(self, word: Word, kind: str, count: int, value: float, deep: float | None):
        self.word, self.kind, self.count, self.value, self.deep = word, kind, count, value, deep
        self.target, self.score = None, 0.0
        self.readings = [(0.0, count, kind, value, deep)]

    def deeps(self) -> dict:
        """What the depth may be, and what the readings lose against the best one."""
        out = {self.deep: 0.0}
        for v, _, _, x, deep in self.readings:
            if x == self.value and deep and 2 * deep == int(2 * deep):
                out.setdefault(deep, v)
        return out

    def best(self, drawn: float) -> tuple:
        """The reading that goes best with a size on the drawing: how good it is, count, value, depth."""
        r = [
            (v - price + likely(x * f, drawn), count, x * f, deep)
            for v, count, _, x, deep in self.readings
            for f, price in ((1, 0.0), (0.1, 2.0), (10, 3.0))
        ]
        return max(r, key=lambda q: q[0])

    def __repr__(self) -> str:
        return f"{self.count}x{self.kind}{self.value} deep {self.deep} -> {self.target and (self.target.view, self.target.at)} {self.score:.2f}"


def parse(words: list) -> list:
    out = []
    number = lambda t: float(t.replace(",", "."))  # noqa: E731
    for d in words:  # DEEP is a part of the note before it, however wide the gap
        if d.text == "DEEP" and not d.up and d.sure > 0.3:
            near = [
                w
                for w in words
                if w.text != "DEEP"
                and not w.up
                and abs(w.y - d.y) < 0.5 * d.h
                and 0 < (d.x - d.w / 2) - (w.x + w.w / 2) < 2 * d.h
                and w.text[-1:].isdigit()
            ]
            if near:
                w = max(near, key=lambda w: w.w)
                left = w.x - w.w / 2
                w.w = d.x + d.w / 2 - left
                w.x = left + w.w / 2
                w.far = 1
                d.sure = 0.0
    for w in words:
        if w.up or w.sure < 0.05:
            continue
        found = []
        for text, v in w.readings:
            m = re.fullmatch(r"(?:(\d+)×)?([ØRC])(\d+(?:[.,]\d+)?)(?:H[78])?(?:[↧×](\d+(?:[.,]\d+)?))?", text)
            if m and number(m[3]) > 0:
                found.append((v, int(m[1] or 1), m[2], number(m[3]), number(m[4]) if m[4] else None))
        if found and found[0][0] == 0.0:
            _, count, kind, value, deep = found[0]
            out.append(Note(w, kind, count, value, deep))
            out[-1].readings = [f for f in found if f[2] == kind]
    return out


def point(sheet: Sheet, space: Space, notes: list, rings: list, bends: list, scale: float) -> None:
    """Follow the lines of the notes to what they belong to. No two notes are about the same."""
    found = []
    for n in notes:
        w, best = n.word, {}
        starts = [(-1, 0), (1, 0)]
        if "×" in w.text.split("Ø")[-1] and w.far < 1:  # DEEP was not recognised, but it must be there
            starts += [(1, d) for d in range(int(2.0 * w.h), int(5.5 * w.h), 3)]
        for side, more in starts:
            edge = w.x + side * (w.w / 2 + 1.0 * MM) + more
            # the line begins level, 4 mm long, at half the height of the text
            level = [
                (covered(sheet.ink, (edge + side * 5, w.y + d), (edge + side * 27, w.y + d)), -abs(d), d) for d in range(-6, 7)
            ]
            if max(level)[0] < 0.8:
                continue
            y = w.y + max(level)[2]
            for ex in range(-7, 8, 2):
                e = np.array([edge + side * 4 * MM + ex, y])
                for f in rings if n.kind == "Ø" else bends:
                    if n.kind != "Ø" and f.round != (n.kind == "R"):
                        continue
                    size = 2 * f.r if n.kind == "Ø" else f.legs[0]
                    fit = n.best(size / scale / MM)
                    if fit[0] < -7:
                        continue
                    v = space.view[f.view]
                    c, r = np.array(f.centre) + v.corner, f.r if n.kind == "Ø" else f.legs[0]
                    if n.kind == "C":
                        tips = [c]
                    elif n.kind == "Ø":
                        tips = [c + (e - c) / max(np.hypot(*(e - c)), 1) * r]
                    else:
                        d = (e - c) / max(np.hypot(*(e - c)), 1)
                        tips = [q for q in (c + d * r, c - d * r) if min(-(q - c) * f.way) > 0.12 * r]
                        if r < 9 * MM:  # the centre of a short arc is not certain
                            q = np.radians(np.arange(12, 80, 6.0))
                            tips += list(c - r * np.c_[f.way[0] * np.cos(q), f.way[1] * np.sin(q)])
                    for tip in tips:
                        far = np.hypot(*(tip - e))
                        if not 5 * MM < far < 64 * MM:
                            continue
                        go = (tip - e) / far
                        s = covered(sheet.ink, e, tip - go * 3)
                        # the arrow ends there, and it is wider before that
                        wide = min(
                            covered(sheet.ink, tip - go * 18 + q, tip - go * 13 + q)
                            for q in (np.array([-go[1], go[0]]) * 2.5, np.array([go[1], -go[0]]) * 2.5)
                        )
                        s += 0.25 * wide + 0.1 * f.share - 0.1 * abs(ex) / 7 + 0.02 * fit[0] + 0.1 * min(np.log(2 * w.sure), 0)
                        if s > max(best.get(id(f), (0, f))[0], 0.85):
                            best[id(f)] = float(s), f
        found += [(s, n, f) for s, f in best.values()]
    if not found:
        return
    rows, cols = list({id(n): n for _, n, _ in found}.values()), list({id(f): f for _, _, f in found}.values())
    good = np.zeros((len(rows), len(cols)))
    for s, n, f in found:
        good[next(i for i, q in enumerate(rows) if q is n), next(i for i, q in enumerate(cols) if q is f)] = s
    for i, j in zip(*linear_sum_assignment(-good)):
        if good[i, j] > 0:
            n = rows[i]
            n.score, n.target = float(good[i, j]), cols[j]
            _, n.count, n.value, n.deep = n.best((2 * n.target.r if n.kind == "Ø" else n.target.legs[0]) / scale / MM)


# ---------------------------------------------------------------- how deep round things are


def strip(v: View, upright: bool, at: float, slack: int = 3, more: int = 0) -> tuple:
    """Along a line in a view, from edge to edge and some pixels more: is there ink on it, and how wide is it (millimetres)?"""
    k, c = int(upright), int(round(at)) + OUT
    n = int(round(v.h if upright else v.w))
    on, wide = (q if upright else q.T for q in (v.on[k], v.wide[k]))
    part = slice(OUT - more, OUT + n + 1 + more), slice(c - slack, c + slack + 1)
    return on[part].any(axis=1), wide[part].max(axis=1)


class Round:
    """A hole or a boss: its axis, the nodes of its centre on the other two axes, its real radius, and between which nodes it is there."""

    def __init__(self, ring: Ring, axis: int, at: tuple, drawn: float):
        self.ring, self.axis, self.at, self.drawn = ring, axis, at, drawn
        self.real, self.spans, self.doubt = None, [], 1.0


def side_views(space: Space, q: Round) -> list:
    """For both views from the side: the view, whether the axis runs down the paper in it, and where the outline is in it."""
    out = []
    for name in space.view:
        if space.normal(name) == q.axis:
            continue
        (ka, _), (kb, _) = ALONG[name]
        down = kb == q.axis
        other = ka if down else kb
        there = ALONG[q.ring.view][1][0] == other  # is that axis upright in the view with the circle?
        _, c = space.axis(q.ring.view, there, q.ring.centre[there])
        out.append((name, down, space.paper(name, not down, c)))
    return out


def depths(space: Space, lengths: Lengths, rounds: list, notes: list, scale: float) -> None:
    """Find for everything round between which nodes of its axis the two outlines are there, in both views from the side."""
    for q in rounds:
        k = q.axis
        n = int(round(space.size[k])) + 1
        there, one, cap = np.ones(n), np.ones(n), np.ones(n)
        t = np.arange(n, dtype=float)
        for name, down, c in side_views(space, q):
            v = space.view[name]
            p = np.round(np.array([space.paper(name, down, a) for a in t])).astype(int)
            best = -1.0
            for off in (0, -3, 3, -6, 6, -9, 9):  # the paper is not the same size everywhere
                two = []
                for side in (-1, 1):
                    on, _ = strip(v, down, c + off + side * q.drawn, 4)
                    on = cv2.morphologyEx(on.astype(np.uint8)[:, None], cv2.MORPH_CLOSE, np.ones((15, 1), np.uint8))[
                        :, 0
                    ]  # dashes
                    two.append(on[np.clip(p, 0, len(on) - 1)])
                both = float(np.minimum(*two).sum()) - 1.5 * abs(off)
                if both > best + 12 or off == 0:
                    best, sides, c_ = both, two, c + off
            c = c_
            there, one = np.minimum(there, np.minimum(*sides)), np.minimum(one, np.maximum(*sides))
            a, b = int(c - q.drawn + 4), int(c + q.drawn - 3)
            on = v.on[int(not down)]
            on = on if down else on.T  # rows along the axis now
            lines = cv2.dilate(on[:, OUT + a : OUT + b], np.ones((5, 1), np.uint8)).mean(axis=1)
            cap = np.minimum(cap, lines[np.clip(p + OUT, 0, len(lines) - 1)])
        q.there, q.one, q.cap = there, one, cap
    deep = [n for n in notes if n.deep is not None and any(q.note is n for q in rounds)]
    while deep:  # one end of these has no other number; the clearest first, for it may be where the next one begins
        found = []
        for note in deep:
            group = [q for q in rounds if q.note is note]
            k = group[0].axis
            there, cap = np.mean([q.there for q in group], axis=0), np.mean([q.cap for q in group], axis=0)
            nodes, group_of = space.nodes[k], lengths.groups(k)
            best = None
            cap[[0, -1]] = 1.0  # the part itself ends there
            for e in (0, *range(6, len(cap) - 6), len(cap) - 1):
                at = space.node(k, float(e), False)
                if cap[e] < 0.3 or at is not None and abs(nodes[at] - e) > 1:
                    continue
                for (i, c), (real, price) in itertools.product(enumerate(nodes), note.deeps().items()):  # the other end
                    if at is not None and group_of[at] == group_of[i]:
                        continue  # that is known already
                    a, b = sorted((e, c))
                    ratio = (b - a) / (real * scale * MM)
                    if not 0.6 < ratio < 1.6:
                        continue
                    inside, out = (
                        there[int(a) + 3 : int(b) - 2],
                        there[int(b) + 4 : int(b) + 30] if e > c else there[max(int(a) - 30, 0) : max(int(a) - 3, 0)],
                    )
                    before = there[max(int(a) - 22, 0) : max(int(a) - 3, 0)] if e > c else there[int(b) + 4 : int(b) + 22]
                    s = (
                        cap[e]
                        + cap[int(np.clip(c, 0, len(cap) - 1))]
                        + inside.mean()
                        - (out.mean() if len(out) else 0)
                        - (0.7 * before.mean() if len(before) else 0)
                        - 2.0 * abs(np.log(ratio))
                        + 0.2 * price
                    )
                    if best is None or s > best[0]:
                        best = s, e, i, real
            if best:
                found.append((best, note, group))
        if not found:
            break
        (s, e, i, real), note, group = max(found, key=lambda f: f[0][0])
        if s < 1.0:
            break
        k = group[0].axis
        a, b = sorted((i, space.node(k, float(e))), key=lambda i: space.nodes[k][i])
        lengths.links[k].append((a, b, real))
        for q in group:
            q.ends = a, b
        deep.remove(note)
    for q in rounds:
        order = np.argsort(space.nodes[q.axis])
        c = np.array(space.nodes[q.axis])[order]
        share, half = (
            [float(w[int(a) + 3 : int(b) - 2].mean()) if b - a > 6 else 0.0 for a, b in itertools.pairwise(c)]
            for w in (q.there, q.one)
        )
        for _ in share:  # one of the two lines may be missing for a bit, where something else cuts into the hole
            for i, v in enumerate(share):
                if 0.18 < v < 0.55 and half[i] > 0.6 and max(share[max(i - 1, 0) : i + 2]) > 0.55:
                    share[i] = 0.6
        q.share = share
        if getattr(q, "ends", None):
            q.spans = [q.ends]
            continue
        for i, v in enumerate(share):
            if v > 0.55:
                if q.spans and q.spans[-1][1] == int(order[i]):
                    q.spans[-1] = q.spans[-1][0], int(order[i + 1])
                else:
                    q.spans.append((int(order[i]), int(order[i + 1])))


def round_things(space: Space, rings: list, notes: list, scale: float) -> list:
    """Every circle with the number that belongs to it."""
    out, own = [], {}
    for name in space.view:
        # a note says how many circles it is about, and circles of two notes may have been drawn with nearly the same radius
        here = [r for r in rings if r.view == name]
        places = [n for n in notes if n.kind == "Ø" and n.target and n.target.view == name for _ in range(n.count)]
        if here and places:
            off = np.array([[abs(n.target.r - r.r) if n.target is not r else -9.0 for n in places] for r in here])
            off = np.where(off < np.array([max(2.5, 0.03 * r.r) for r in here])[:, None], off, 50.0)
            for i, j in zip(*linear_sum_assignment(off)):
                if off[i, j] < 50:
                    own[id(here[i])] = places[j]
    for r in rings:
        if r.share < 0.93 and id(r) not in own:  # every circle has a note; the one of a clear circle may not have been read
            continue
        k = space.normal(r.view)
        (ka, _), _ = ALONG[r.view]
        q = Round(r, k, r.at if ka < ALONG[r.view][1][0] else r.at[::-1], r.r)
        q.note = own.get(id(r))
        q.real = q.note.value / 2 if q.note else round(4 * r.r / MM / scale) / 4
        out.append(q)
    return out


# ---------------------------------------------------------------- full and empty cells


class Cut:
    """A corner of the part, along an axis: nodes of the corner on the other two axes, which way the material was taken
    from it, in pixels along these axes, and the real lengths. A round one has its radius twice."""

    def __init__(self, axis: int, at: tuple, legs: tuple, real: tuple, is_round: bool):
        self.axis, self.at, self.legs, self.real, self.round = axis, at, legs, real, is_round


def cuts(space: Space, lengths: Lengths, bends: list, notes: list, scale: float, cells: Cells | None = None) -> list:
    """The corners that the notes speak of, and the slopes that run from node to node. Once the cells are known they say
    where corners are at all."""
    out, used = [], set()

    def real(c: Corner) -> bool:
        if cells is None:
            return True
        axes = [ALONG[c.view][q] for q in (0, 1)]
        way = [w * s for w, (_, s) in zip(c.way, axes)]
        at = list(c.at)
        if axes[0][0] > axes[1][0]:
            way, at = way[::-1], at[::-1]
        return cells.corner(space.normal(c.view), at, way)

    def take(c: Corner, real: tuple | None) -> None:
        k = space.normal(c.view)
        axes = [ALONG[c.view][q] for q in (0, 1)]
        at, legs = list(c.at), [w * s * g for w, (_, s), g in zip(c.way, axes, c.legs)]
        if axes[0][0] > axes[1][0]:
            at, legs = at[::-1], legs[::-1]
            real = real[::-1] if real else None
        out.append(Cut(k, tuple(at), tuple(legs), real, c.round))
        used.add((c.view, c.at))

    for n in notes:
        if n.kind == "Ø" or n.target is None:
            continue
        t = n.target
        like = [
            c
            for c in bends
            if c.view == t.view
            and c.round == t.round
            and not c.node_legs
            and real(c)
            and abs(c.legs[0] - t.legs[0]) < max(12, 0.22 * t.legs[0])
        ]
        like = like or [t]
        like.sort(key=lambda c: (c is not t, -c.share - c.free + 0.05 * abs(c.legs[0] - t.legs[0])))
        for c in like[: n.count]:
            take(c, (n.value, n.value))
            if not c.round:  # where it ends nobody else says
                for q in (0, 1):
                    k, sign = ALONG[c.view][q]
                    here = space.nodes[k][c.at[q]]
                    far = here + c.way[q] * sign * c.legs[q]
                    j = space.node(k, far)
                    a, b = sorted((c.at[q], j), key=lambda i: space.nodes[k][i])
                    if (a, b) not in {(u, v) for u, v, _ in lengths.links[k]}:
                        lengths.links[k].append((a, b, n.value))
    if cells is not None:  # round corners whose note was not read
        for c in bends:
            if (
                c.round
                and (c.view, c.at) not in used
                and c.share > 0.95
                and c.free > 0.9
                and c.legs[0] > 4 * MM * scale
                and real(c)
            ):
                take(c, (round(2 * c.legs[0] / MM / scale) / 2,) * 2)
    for c in bends:
        if c.node_legs:
            opposite = (
                c.view,
                tuple(
                    space.node(
                        ALONG[c.view][q][0],
                        space.nodes[ALONG[c.view][q][0]][c.at[q]] + c.way[q] * ALONG[c.view][q][1] * c.legs[q],
                        False,
                    )
                    for q in (0, 1)
                ),
            )
            if (c.view, c.at) in used or opposite in used:
                continue
            other = next((d for d in bends if d.node_legs and (d.view, d.at) == opposite), None)
            if other is None or beyond(space, c) >= beyond(space, other):
                take(c, None)
    return out


class Cells:
    """The space between the planes. The lines in the views say which cells are full."""

    def __init__(self, space: Space, rounds: list, bent: list, bold: float):
        self.space, self.rounds, self.bent, self.bold = space, rounds, bent, bold
        centres = [
            {q.at[[a for a in range(3) if a != q.axis].index(k)] for q in rounds if q.axis != k and q.spans} for k in range(3)
        ]
        for c in bent:  # unless there is a corner, too
            for k, i in zip((a for a in range(3) if a != c.axis), c.at):
                centres[k].discard(i)
        self.planes = []
        for k in range(3):
            order = [int(i) for i in np.argsort(space.nodes[k])]
            self.planes.append([i for i in order if i not in centres[k] or i in (order[0], order[-1])])

    def corner(self, axis: int, at: tuple, way: tuple) -> bool:
        """Is there somewhere along an axis a corner at these nodes, with the odd quarter on that side?"""
        a, b = (k for k in range(3) if k != axis)
        if at[0] not in self.planes[a] or at[1] not in self.planes[b]:
            return False
        ia, ib = self.planes[a].index(at[0]), self.planes[b].index(at[1])
        f = np.pad(np.moveaxis(self.full, axis, 2), ((1, 1), (1, 1), (0, 0)))
        own = ia + (way[0] > 0), ib + (way[1] > 0)
        others = [f[i, j] for i in (ia, ia + 1) for j in (ib, ib + 1) if (i, j) != own]
        return bool(np.all([o != f[own] for o in others], axis=0).any())

    def _costs(self, name: str, down: bool, i: int) -> tuple:
        """Along a plane in a view, point by point: what it costs to say that there is no line, a hidden one, a visible one."""
        space = self.space
        v = space.view[name]
        k, other = ALONG[name][down][0], ALONG[name][not down][0]  # the plane is across axis k, the line runs along `other`
        at = space.paper(name, down, space.nodes[k][i])
        more = 90  # look beyond the view, too
        on, wide = strip(v, not down, at, 4, more)
        some = on & (wide > 0.05)
        thick = some & (wide > self.bold)
        middle = np.clip((wide - 0.235) / 0.07, 0, 1)  # from a thin line to one of the pen for hidden lines
        # a dash is not longer than 4.5 mm: what goes on without a gap is an extension line that crosses the view
        bump = cv2.morphologyEx(thick.astype(np.uint8)[:, None], cv2.MORPH_OPEN, np.ones((26, 1), np.uint8))[:, 0] > 0
        edges = np.flatnonzero(np.diff(np.r_[0, (some & ~bump).astype(int), 0]))
        for p, q in zip(edges[::2], edges[1::2]):
            if q - p > 46:
                middle[p:q] = 0
                thick[p:q] = False
            elif p > 3 and q < len(some) - 3 and not some[p - 3 : p].any() and not some[q : q + 3].any():
                middle[p:q] = np.maximum(middle[p:q], 0.7)
        on, wide, some, thick, middle = (q[more : len(q) - more] for q in (on, wide, some, thick, middle))
        n = len(on)
        none = np.where(thick, 1.5, np.where(some, 0.25 + 0.75 * middle, 0.0))
        hidden = np.where(thick, 1.0, np.where(some, 0.6 * (1 - middle), 0.8))
        visible = np.where(thick, 0.0, np.where(some, 0.8 + 0.4 * (1 - middle), 1.5))
        to = lambda c: int(np.clip(round(space.paper(name, not down, c)), 0, n - 1))  # noqa: E731

        def part(a, b, more=2):
            a, b = sorted((to(a), to(b)))
            return slice(max(a - more, 0), b + more + 1)

        for q in self.rounds:
            if not q.spans:
                continue
            axes = [a for a in range(3) if a != q.axis]
            if q.axis == space.normal(name):
                # inside the circle one may see what is behind, and a boss hides it
                c = [space.nodes[a][j] for a, j in zip(axes, q.at)]
                here, there = (c[axes.index(k)], c[axes.index(other)])
                d = abs(space.nodes[k][i] - here)
                if d < q.drawn - 8:  # where the line crosses the circle itself there is nothing to learn
                    t = np.arange(n) - space.paper(name, not down, there)
                    z = np.abs(np.hypot(t, d) - q.drawn) < 9
                    for m in (none, hidden, visible):
                        m[z] = 0.0
                if d < q.drawn:
                    w = np.sqrt(q.drawn**2 - d**2)
                    z = part(there - w, there + w)
                    hidden[z] = visible[z] = np.minimum(hidden[z], visible[z])
            elif q.axis == k and any(i in e for e in q.spans):
                # the flat end of a hole
                c = space.nodes[other][q.at[axes.index(other)]]
                z = part(c - q.drawn, c + q.drawn, 3)
                for m in (none, hidden, visible):
                    m[z] = np.where(some[z], 0.0, m[z])
        for c in self.bent:
            axes = [a for a in range(3) if a != c.axis]
            if c.axis == space.normal(name):
                q = axes.index(k)
                if c.at[q] == i:  # the sharp corner is not there
                    here = space.nodes[other][c.at[1 - q]]
                    z = part(here, here + c.legs[1 - q], 3)
                    for m in (none, hidden, visible):
                        m[z] = np.where(thick[z], m[z], 0.0)
            elif k != c.axis and not c.round:  # where a slope begins there is a line of its own
                q = axes.index(k)
                if abs(space.nodes[k][i] - space.nodes[k][c.at[q]] - c.legs[q]) < 8:
                    for m in (none, hidden, visible):
                        m[:] = np.where(some, 0.0, m)
        return none, hidden, visible

    def solve(self) -> np.ndarray:
        from ortools.sat.python import cp_model

        space = self.space
        shape = [len(p) - 1 for p in self.planes]
        m = cp_model.CpModel()
        full = np.array([m.new_bool_var(f"c{i}") for i in range(int(np.prod(shape)))], dtype=object).reshape(shape)
        off, on = m.new_constant(0), m.new_constant(1)
        terms, base = [], 0
        del on
        for name in space.view:
            (ka, sa), (kb, sb) = ALONG[name]
            kn = space.normal(name)
            f = np.transpose(full, (ka, kb, kn))
            # from the eye into the depth
            f = f[:, :, ::-1] if name in ("front", "top", "right") else f
            n = f.shape[2]
            first = {}
            outside = [off] * n

            def seen(i, j):
                """Is something full up to here?"""
                if not (0 <= i < f.shape[0] and 0 <= j < f.shape[1]):  # noqa: B023
                    return outside  # noqa: B023
                if (i, j) not in first:  # noqa: B023
                    row, last = [], None
                    for c in f[i, j]:  # noqa: B023
                        if last is None:
                            row.append(c)
                        else:
                            x = m.new_bool_var("")
                            m.add_max_equality(x, [last, c])
                            row.append(x)
                        last = row[-1]
                    first[i, j] = row  # noqa: B023
                return first[i, j]  # noqa: B023

            def differ(p, q):
                """A variable: are two rows different somewhere?"""
                d = []
                for a, b in zip(p, q):
                    if a is b:
                        continue
                    x = m.new_bool_var("")
                    m.add(a != b).only_enforce_if(x)
                    m.add(a == b).only_enforce_if(x.negated())
                    d.append(x)
                x = m.new_bool_var("")
                m.add_max_equality(x, d)
                return x

            for down in (False, True):
                k, other = ALONG[name][down][0], ALONG[name][not down][0]
                for a, node in enumerate(self.planes[k]):
                    none, hidden, visible = self._costs(name, down, node)
                    for b, (lo, hi) in enumerate(itertools.pairwise(self.planes[other])):
                        p, q = sorted(int(round(space.paper(name, not down, space.nodes[other][e]))) for e in (lo, hi))
                        z = slice(p + 4, max(q - 3, p + 6))
                        size = min(q - p, 240) / 8
                        c = [float(w[z].mean()) * size if len(w[z]) else 0.0 for w in (none, hidden, visible)]
                        c = [int(round(100 * w)) for w in c]
                        if k == ka:
                            left, right = (a - 1, b), (a, b)
                        else:
                            left, right = (b, a - 1), (b, a)
                        rows = [f[q] if 0 <= q[0] < f.shape[0] and 0 <= q[1] < f.shape[1] else outside for q in (left, right)]
                        any_, first_ = differ(*rows), differ(seen(*left), seen(*right))
                        base += c[0]
                        terms += [(c[1] - c[0]) * any_, (c[2] - c[1]) * first_]
            del sa, sb
        # Where a corner is cut off its own lines say nothing about the little block that it is taken from: that goes with
        # the block next to it, across the corner.
        for c in self.bent:
            a, b = (k for k in range(3) if k != c.axis)
            f = np.moveaxis(full, c.axis, 2)
            cell = []
            for k, node, leg in zip((a, b), c.at, c.legs):
                here = space.nodes[k][node]
                end = [i for i in self.planes[k] if abs(space.nodes[k][i] - here - leg) < 8 and i != node]
                if node in self.planes[k] and end:
                    i, j = self.planes[k].index(node), self.planes[k].index(end[0])
                    if abs(i - j) == 1:
                        cell.append((min(i, j), 1 if j > i else -1))
            if len(cell) == 2:
                (i, di), (j, dj) = cell
                if 0 <= i + di < f.shape[0] and 0 <= j + dj < f.shape[1]:
                    for p, q in zip(f[i, j], f[i + di, j + dj]):
                        x = m.new_bool_var("")
                        m.add(p != q).only_enforce_if(x)
                        m.add(p == q).only_enforce_if(x.negated())
                        terms.append(400 * x)
        m.minimize(sum(terms) + base)
        s = cp_model.CpSolver()
        s.parameters.max_time_in_seconds = 60
        s.parameters.num_workers = 1
        s.parameters.random_seed = 1
        self.state = s.solve(m)
        self.cost = s.objective_value
        self.full = np.vectorize(lambda v: bool(s.value(v)))(full)
        return self.full


class Solid:
    """The part as the numbers make it."""

    def __init__(self, space: Space, lengths: Lengths, rounds: list, bent: list, cells: Cells, scale: float):
        self.full = full = cells.solve()
        self.cells, self.bent = cells, bent
        self.at = [self._places(space.nodes[k], lengths.real(k), scale) for k in range(3)]
        self.planes = [np.array([self.at[k][i] for i in cells.planes[k]]) for k in range(3)]
        self.round = []  # axis, centre, radius, from, to, is it a boss
        drawn = [np.array([space.nodes[k][i] for i in cells.planes[k]]) for k in range(3)]
        for q in rounds:
            axes = [a for a in range(3) if a != q.axis]
            order = sorted(range(len(space.nodes[q.axis])), key=lambda i: space.nodes[q.axis][i])  # noqa: B023
            for a, b in q.spans:
                for i, j in itertools.pairwise(order[order.index(a) : order.index(b) + 1]):
                    middle = (space.nodes[q.axis][i] + space.nodes[q.axis][j]) / 2
                    c = [0, 0, 0]
                    for k, v in zip([*axes, q.axis], [space.nodes[axes[0]][q.at[0]], space.nodes[axes[1]][q.at[1]], middle]):
                        c[k] = int(np.clip(np.searchsorted(drawn[k], v) - 1, 0, full.shape[k] - 1))
                    # where there is no material a boss stands, and a smaller circle in it is a hole again
                    wider = sum(
                        o is not q
                        and o.axis == q.axis
                        and o.at == q.at
                        and o.drawn > q.drawn + 3
                        and any(space.nodes[q.axis][u] < middle < space.nodes[q.axis][w] for u, w in o.spans)
                        for o in rounds
                    )
                    boss = not full[tuple(c)] and wider % 2 == 0
                    self.round.append(
                        (
                            q.axis,
                            (self.at[axes[0]][q.at[0]], self.at[axes[1]][q.at[1]]),
                            q.real,
                            self.at[q.axis][i],
                            self.at[q.axis][j],
                            boss,
                        )
                    )
        self.round.sort(key=lambda r: not r[5])

    @staticmethod
    def _places(nodes: list, real: list, scale: float) -> list:
        """Real places; where a number is missing the drawing has to do."""
        known = sorted((c, r) for c, r in zip(nodes, real) if r is not None)
        out = []
        for c, r in zip(nodes, real):
            if r is None:
                near = min(known, key=lambda q: abs(q[0] - c))  # noqa: B023
                r = near[1] + round(2 * (c - near[0]) / MM / scale) / 2
            out.append(r)
        return out

    def inside(self, p: np.ndarray) -> np.ndarray:
        q = [np.searchsorted(self.planes[k], p[:, k]) - 1 for k in range(3)]
        ok = np.all([(i >= 0) & (i < n) for i, n in zip(q, self.full.shape)], axis=0)
        r = np.zeros(len(p), bool)
        r[ok] = self.full[tuple(i[ok] for i in q)]
        for c in self.bent:
            a, b = (k for k in range(3) if k != c.axis)
            ia, ib = (self.cells.planes[k].index(j) for k, j in zip((a, b), c.at))
            f = np.pad(np.moveaxis(self.full, c.axis, 2), ((1, 1), (1, 1), (0, 0)))
            sa, sb = (1 if g > 0 else -1 for g in c.legs)
            x0, y0 = self.at[a][c.at[0]], self.at[b][c.at[1]]
            if c.real:
                la, lb = c.real
            else:  # to the next nodes
                la, lb = (
                    abs(
                        self.at[k][
                            min(
                                range(len(self.at[k])),
                                key=lambda j: abs(self.cells.space.nodes[k][j] - self.cells.space.nodes[k][i] - g),
                            )
                        ]
                        - v
                    )
                    for k, i, g, v in zip((a, b), c.at, c.legs, (x0, y0))
                )
            u, v = (p[:, a] - x0) * sa, (p[:, b] - y0) * sb
            if c.round:
                m = (u >= 0) & (v >= 0) & (u < la) & (v < la) & ((la - u) ** 2 + (la - v) ** 2 > la**2)
            else:
                m = (u >= 0) & (v >= 0) & (u / la + v / lb < 1)
            own = ia + (sa > 0), ib + (sb > 0)
            others = [(i, j) for i in (ia, ia + 1) for j in (ib, ib + 1) if (i, j) != own]
            for layer in range(f.shape[2]):
                if all(f[i, j, layer] != f[(*own, layer)] for i, j in others):
                    r[m & (q[c.axis] == layer)] = not f[(*own, layer)]
        for k, at, radius, lo, hi, boss in self.round:
            a, b = (i for i in range(3) if i != k)
            m = (p[:, a] - at[0]) ** 2 + (p[:, b] - at[1]) ** 2 < radius**2
            r[m & (p[:, k] >= lo) & (p[:, k] <= hi)] = boss
        return r


def read(img: np.ndarray, reader: Reader) -> Solid:
    sheet = Sheet(img)
    text = writing(sheet.ink, reader)
    space = Space(sheet)
    dims, scale = dimensions(sheet, text, space)
    lengths = Lengths(space, dims)
    rings = circles(space, scale)
    bends = corners(space, scale, [r for r in rings if r.share > 0])
    notes = parse(text)
    point(sheet, space, notes, rings, bends, scale)
    rounds = round_things(space, rings, notes, scale)
    depths(space, lengths, rounds, notes, scale)
    bends = corners(space, scale, [q.ring for q in rounds if q.spans])  # now all places are known
    lost = [n for n in notes if n.target is None or n.kind != "Ø"]
    point(sheet, space, lost, rings, bends, scale)
    bent = cuts(space, lengths, bends, notes, scale)
    cells = Cells(space, rounds, bent, sheet.bold_from)
    cells.solve()
    bent = cuts(space, lengths, bends, notes, scale, cells)
    return Solid(space, lengths, rounds, bent, Cells(space, rounds, bent, sheet.bold_from), scale)


def main() -> None:
    folder, out = Path(sys.argv[1]), Path(sys.argv[2])
    points = np.loadtxt(folder / "points.csv", delimiter=",", skiprows=1)
    full = read(cv2.imread(str(folder / "drawing.jpg")), Reader()).inside(points)
    out.write_text("inside\n" + "\n".join(str(int(v)) for v in full) + "\n")


if __name__ == "__main__":
    main()
