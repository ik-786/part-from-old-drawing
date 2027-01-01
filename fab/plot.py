"""Ink on paper: a clean picture of a sheet, white on black, 0 to 1."""

from __future__ import annotations

import itertools

import cv2
import numpy as np
from draft import SHEET, Sheet, Style

DPI = 200
PX = DPI / 25.4  # pixels per millimetre


def _wobble(p: np.ndarray, rng, amount: float) -> np.ndarray:
    """A pen along a ruler is not quite straight."""
    out = [p[0]]
    for a, b in itertools.pairwise(p):
        n = max(int(np.hypot(*(b - a)) / 3), 1)
        t = np.linspace(0, 1, n + 1)[1:, None]
        out.extend(a + (b - a) * t)
    q = np.array(out)
    if len(q) > 4 and amount:
        k = np.exp(-0.5 * (np.arange(-6, 7) / 2.5) ** 2)
        e = np.stack([np.convolve(rng.normal(0, 1, len(q) + 12), k / np.sqrt((k**2).sum()), "valid") for _ in range(2)], 1)
        q = q + e * amount
    return q


def _dashes(p: np.ndarray, pattern: tuple, rng) -> list:
    """Cut a line into dashes; the first and the last one touch the ends."""
    d = np.r_[0, np.cumsum(np.hypot(*np.diff(p, axis=0).T))]
    at = lambda s: np.array([np.interp(s, d, p[:, 0]), np.interp(s, d, p[:, 1])]).T  # noqa: E731
    total, period = d[-1], sum(pattern)
    n = max(round((total - pattern[0]) / period), 0)
    if n == 0:
        return (
            [p]
            if total < pattern[0] * 1.3 or len(pattern) > 2
            else [at(np.linspace(0, total * 0.42, 6)), at(np.linspace(total * 0.58, total, 6))]
        )
    k = total / (n * period + pattern[0])
    out, s = [], 0.0
    for _ in range(n + 1):
        t = s
        for i in range(0, len(pattern), 2):
            on = pattern[i] * k
            e = min(t + on * (1 + rng.normal(0, 0.05)), total)
            if t < total - 1e-6:
                out.append(at(np.linspace(t, e, max(int(on), 3))))
            t += (pattern[i] + pattern[i + 1]) * k
        s += period * k
    return out


def ink(sheet: Sheet, style: Style, rng: np.random.Generator) -> np.ndarray:
    up = 2  # drawn twice as large
    w, h = int(round(SHEET[0] * PX)), int(round(SHEET[1] * PX))
    img = np.zeros((h * up, w * up), np.uint8)
    width = {
        "visible": style.thick,
        "frame": 0.7,
        "hidden": style.thin * 1.45,
        "centre": style.thin,
        "thin": style.thin,
        "text": max(style.thin * 1.45, 0.28),
        "tick": style.thick,
        "symbol": 0.35,
        "fill": 0.1,
    }
    f = 16

    def px(p):
        q = np.asarray(p, float) * PX * up
        q = np.c_[q[:, 0], h * up - q[:, 1]]
        return np.round(q * f).astype(np.int32)

    for s in sheet.ink:
        shaky = 0.05 * style.shaky if s.kind in ("visible", "hidden", "centre", "thin") else 0.0
        if s.kind == "fill":
            cv2.fillPoly(img, [px(s.pts)], 255, cv2.LINE_AA, 4)
            continue
        if s.kind == "hidden":
            parts = _dashes(_wobble(s.pts, rng, shaky), style.dash, rng)
        elif s.kind == "centre":
            parts = _dashes(_wobble(s.pts, rng, shaky), (9.0, 1.2, 1.6, 1.2), rng)
        else:
            parts = [_wobble(s.pts, rng, shaky)]
        for p in parts:
            t = max(width[s.kind] * (1 + rng.normal(0, 0.07)), 0.12) * PX * up
            cv2.polylines(img, [px(p)], False, 255, max(int(round(t)), 1), cv2.LINE_AA, 4)
    return cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
