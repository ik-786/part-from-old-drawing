"""Checks that every sheet of the task has one answer, and that its numbers lead to it.

    python dev/check_sheets.py

It looks at what was put on paper, not at how it was planned: the numbers and notes as they are written, and the lines of the views.

1. One part only: no other arrangement of full and empty blocks gives the same three views (a SAT solver looks for a second one).
2. Nothing missing, nothing twice: along every axis the numbers and notes connect all faces, ends of holes and centres, without
   a loop, and lead to their real places.
3. The CAD kernel and the definition of the part agree at every point. (This happens while a sheet is made.)
"""

from __future__ import annotations

import os
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "fab"), str(ROOT / "dev")]

from draft import ORIENT  # noqa: E402
from make import produce  # noqa: E402
from make_sheets import FIRST  # noqa: E402
from part import across  # noqa: E402
from parts import PARTS  # noqa: E402
from rules import others  # noqa: E402


def size(text: str) -> float:
    return float(text.replace(",", "."))


def lengths(r) -> list:
    """What the sheet says: axis, two places as they are drawn, the real distance."""
    out = [(d.axis, d.a, d.b, size(d.text.split("±")[0])) for d in r.drawing.dims]
    for c in r.drawing.calls:
        m = re.fullmatch(r"(?:\d+×)?([ØRC])([\d.,]+)(?:H[78])?(?:[↧×]([\d.,]+)(?: DEEP)?)?", c.text)
        if not m:
            raise ValueError(f"what is {c.text}?")
        axis = next(k for k in range(3) if k not in ORIENT[c.view][::2])
        if m[1] == "Ø" and m[3]:
            out += list({(axis, q.lo, q.hi, size(m[3])) for q in r.drawn.cyls if q.axis == axis and abs(q.r - c.r) < 1e-6})
        if m[1] == "C":
            for q, now in zip(r.drawn.slopes, r.part.slopes):
                if q.axis == axis and now.legs == (size(m[2]),) * 2:
                    for k, at, way, leg in zip(across(axis), q.at, r.drawn._way(q), q.legs):
                        out.append((k, *sorted((at, at - way * leg)), size(m[2])))
    return sorted({(k, round(min(a, b), 4), round(max(a, b), 4), v) for k, a, b, v in out})


def check(name: str) -> str:
    r = produce(PARTS[name], FIRST + list(PARTS).index(name))
    if others(r.drawn, r.drawing.views) != 1:
        return f"{name}: another part has the same views"
    links = lengths(r)
    for k in range(3):
        drawn, real = ([round(v, 4) for v in p.positions(k)] for p in (r.drawn, r.part))
        near = lambda v: min(range(len(drawn)), key=lambda i: abs(drawn[i] - v))  # noqa: B023, E731
        mine = [(near(a), near(b), v) for q, a, b, v in links if q == k]
        at, again = {0: 0.0}, True
        while again:
            again = False
            for a, b, v in mine:
                if (a in at) != (b in at):
                    at[b if a in at else a] = at[a] + v if a in at else at[b] - v
                    again = True
        if len(mine) != len(drawn) - 1 or len(at) != len(drawn):
            return f"{name}: {len(mine)} numbers for {len(drawn)} places along {'xyz'[k]}, and {len(at)} of them follow"
        if any(abs(at[i] - v) > 1e-6 for i, v in enumerate(real)):
            return f"{name}: the numbers along {'xyz'[k]} lead somewhere else"
    print(f"{name:10} one part, {len(links)} numbers for {len(links) + 3} places", flush=True)
    return ""


if __name__ == "__main__":
    with ProcessPoolExecutor(os.cpu_count()) as pool:
        problems = [p for p in pool.map(check, PARTS) if p]
    print("\n".join(problems) or "all sheets are complete")
    sys.exit(len(problems))
