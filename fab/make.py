"""One sheet: who drew it, what was changed since, what the paper has been through, and the points to ask for."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
import solid as cad
from draft import Drawing, NoRoom, Style
from part import Part, Round, across
from plot import ink
from rules import GAP, faults, others
from scan import Age, scan

COMPANIES = [
    "ALDER / PRYCE LTD",
    "NORTHGATE TOOL WORKS",
    "H. VOSS MASCHINENBAU",
    "TARN VALLEY PUMPS",
    "OKAFOR PRECISION",
    "LINDQVIST VERKSTAD",
    "MERIDIAN JIG CO",
    "SABLE + ROOK ENG.",
    "IRONBRIDGE FIXTURES",
    "DELACOTE FRERES",
]
MATERIALS = ["MILD STEEL", "CAST IRON", "BRASS", "ALUMINIUM", "BRONZE", "TOOL STEEL"]


@dataclass
class Product:
    part: Part
    drawn: Part
    style: Style
    age: Age
    image: np.ndarray
    points: np.ndarray
    inside: np.ndarray
    drawing: Drawing


def style_for(rng: np.random.Generator) -> Style:
    pick = lambda *v: v[int(rng.integers(len(v)))]  # noqa: E731
    return Style(
        projection=pick("first", "third"),
        up=bool(rng.random() < 0.55),
        right=bool(rng.random() < 0.6),
        arrow=pick("filled", "filled", "open", "tick", "dot"),
        text=pick("above", "gap"),
        aligned=bool(rng.random() < 0.65),
        point=pick(".", ".", ","),
        zeros=bool(rng.random() < 0.25),
        deep=pick("↧", "DEEP"),
        thick=float(rng.uniform(0.5, 0.75)),
        thin=float(rng.uniform(0.18, 0.26)),
        dash=pick((3.0, 1.1), (2.4, 1.0), (3.8, 1.3)),
        height=float(rng.uniform(3.2, 3.9)),
        chain=float(rng.uniform(0.1, 0.9)),
        shaky=float(rng.uniform(0.4, 1.3)),
        strike=int(pick(0, 0, 1, 2)),
        fits=float(pick(0.0, 0.0, 0.6)),
        underline=bool(rng.random() < 0.4),
    )


def age_for(rng: np.random.Generator) -> Age:
    paper = ["white", "yellow", "blue"][int(rng.choice(3, p=[0.4, 0.35, 0.25]))]
    return Age(
        paper,
        float(rng.uniform(-1.6, 1.6)),
        float(rng.uniform(0.6, 2.0)),
        int(rng.integers(0, 4)),
        int(rng.integers(0, 4)),
        int(rng.integers(60, 420)),
        float(rng.uniform(0.1, 0.45)),
        float(rng.uniform(3, 8)),
        float(rng.uniform(0.6, 0.95)),
        int(rng.integers(74, 90)),
    )


def revise(p: Part, rng: np.random.Generator, changes: int, scale: float = 1.0) -> Part:
    """The part as it was when the lines were drawn: some distances and radii were others then."""
    for _ in range(400):
        maps = []
        gaps = [(k, i) for k in range(3) for i in range(len(p.positions(k)) - 1)]
        chosen = {
            gaps[int(i)]: float(rng.uniform(0.7, 1.4)) for i in rng.choice(len(gaps), min(changes, len(gaps)), replace=False)
        }
        for k in range(3):
            v = p.positions(k)
            at, m = v[0], {v[0]: v[0]}
            for i in range(len(v) - 1):
                step = (v[i + 1] - v[i]) * chosen.get((k, i), 1.0)
                at = round(at + step, 2)
                m[v[i + 1]] = at
            maps.append(m)
        radii = sorted({(type(c).__name__, c.axis, c.r) for c in [*p.cyls, *p.rounds]})
        other = {}
        if changes and radii:
            q = radii[int(rng.integers(len(radii)))]
            other[q] = round(q[2] * float(rng.uniform(0.75, 1.3)), 2)
        old = p.moved(maps, lambda c: other.get((type(c).__name__, c.axis, c.r), c.r))  # noqa: B023
        try:
            if faults(old, GAP / min(scale, 1.0)):
                continue
        except (ValueError, KeyError):
            continue
        # equal corners stay equal, or they would need two notes
        if any(abs(a.legs[0] - a.legs[1]) < 0.01 < abs(b.legs[0] - b.legs[1]) for a, b in zip(p.slopes, old.slopes)):
            continue
        return old
    raise NoRoom(f"{p.name}: no older version")


def ask(p: Part, body, rng: np.random.Generator, count: int = 400) -> tuple:
    """Points on both sides of every face of the part, at least 0.2 mm from any face, and some anywhere."""
    size = np.array(p.size())
    seeds = []
    for k in range(3):
        for v in p.planes(k):
            q = rng.uniform(-1, size + 1, (400, 3))
            q[:, k] = v
            n = np.zeros(3)
            n[k] = 1
            seeds.append((q, np.tile(n, (400, 1))))
    for c in p.cyls:
        a, b = across(c.axis)
        t = rng.uniform(0, 2 * np.pi, 300)
        q, n = np.zeros((300, 3)), np.zeros((300, 3))
        n[:, a], n[:, b] = np.cos(t), np.sin(t)
        q[:, a], q[:, b], q[:, c.axis] = c.at[0] + c.r * np.cos(t), c.at[1] + c.r * np.sin(t), rng.uniform(c.lo, c.hi, 300)
        seeds.append((q, n))
        q = q.copy()
        s = np.sqrt(rng.uniform(0, 0.8, 300))
        q[:, a], q[:, b] = c.at[0] + c.r * s * np.cos(t), c.at[1] + c.r * s * np.sin(t)
        for v in (c.lo, c.hi):
            w = q.copy()
            w[:, c.axis] = v
            n = np.zeros((300, 3))
            n[:, c.axis] = 1
            seeds.append((w, n))
    for t in [*p.rounds, *p.slopes]:
        quadrant, _, _ = p.bend(t.axis, t.at)
        a, b = across(t.axis)
        sa, sb = (1 if quadrant in (0, 2) else -1), (1 if quadrant in (0, 1) else -1)
        q, n = np.zeros((300, 3)), np.zeros((300, 3))
        q[:, t.axis] = rng.uniform(0, size[t.axis], 300)
        if isinstance(t, Round):
            w = rng.uniform(0.15, np.pi / 2 - 0.15, 300)
            u, v, nu, nv = t.r * (1 - np.cos(w)), t.r * (1 - np.sin(w)), -np.cos(w), -np.sin(w)
        else:
            f = rng.uniform(0.05, 0.95, 300)
            u, v = t.legs[0] * f, t.legs[1] * (1 - f)
            m = np.hypot(*t.legs)
            nu, nv = np.full(300, t.legs[1] / m), np.full(300, t.legs[0] / m)
        q[:, a], q[:, b], n[:, a], n[:, b] = t.at[0] - sa * u, t.at[1] - sb * v, -sa * nu, -sb * nv
        seeds.append((q, n))
    ball = np.array([(x, y, z) for x in (-1, 0, 1) for y in (-1, 0, 1) for z in (-1, 0, 1) if (x, y, z) != (0, 0, 0)], float)
    ball *= 0.2 / np.linalg.norm(ball, axis=1)[:, None]

    def clear(q):
        s = p.inside((q[:, None] + ball[None]).reshape(-1, 3)).reshape(len(q), -1)
        return s.all(axis=1) | ~s.any(axis=1)

    pairs = []
    for q, n in seeds:
        d = rng.uniform(0.23, 0.45, (len(q), 1))
        x, y = np.round(q + n * d, 2), np.round(q - n * d, 2)
        ok = (p.inside(x) != p.inside(y)) & clear(x) & clear(y)
        i = np.flatnonzero(ok)
        if len(i):
            pairs.append((x[i], y[i]))
    out = []
    turn = 0
    while len(out) < count * 0.85:
        x, y = pairs[turn % len(pairs)]
        j = turn // len(pairs)
        if j < len(x):
            out += [x[j], y[j]]
        turn += 1
        if turn > 400 * len(pairs):
            break
    q = np.round(rng.uniform(-2, size + 2, (4000, 3)), 2)
    q = q[clear(q)]
    pts = np.array([*out, *q][:count])
    pts = pts[rng.permutation(len(pts))] + 0.0
    truth = cad.inside(body, pts)
    if (truth != p.inside(pts)).any():
        raise AssertionError(f"{p.name}: the CAD kernel and the features do not agree")
    return pts, truth


def produce(p: Part, seed: int, changes: int = 2, style: Style | None = None, age: Age | None = None) -> Product:
    rng = np.random.default_rng(seed)
    problems = faults(p)
    if problems:
        raise ValueError(f"{p.name}: {problems}")
    body = cad.solid(p)
    pts, truth = ask(p, body, rng)
    why = None
    for _ in range(30):
        s, a = style or style_for(rng), age or age_for(rng)
        try:
            old = revise(p, rng, changes)
            d = Drawing(
                p,
                old,
                s,
                rng,
                {
                    "company": COMPANIES[int(rng.integers(len(COMPANIES)))],
                    "number": f"{'ABCDEFGHKLMNPRST'[int(rng.integers(16))]}{int(rng.integers(100, 9999))}-{int(rng.integers(1, 40))}",
                    "material": MATERIALS[int(rng.integers(len(MATERIALS)))],
                    "drawn": f"{'ABCDEFGHJKLMNPRSTW'[int(rng.integers(18))]}.{'ABCDEFGHJKLMNPRSTW'[int(rng.integers(18))]}.",
                },
            )
            if others(old, d.views) != 1:
                raise NoRoom("the views do not settle the part")
            sheet = d.make()
        except NoRoom as e:
            why = e
            continue
        img = scan(ink(sheet, s, rng), a, rng)
        ok, data = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, a.quality])
        return Product(p, old, s, a, data, pts, truth, d)
    raise NoRoom(f"{p.name}: {why}")
