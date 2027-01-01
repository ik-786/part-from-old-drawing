"""What happens to a sheet in fifty years: folds, stains, worn ink, a print on blue paper, and a scanner in a hurry."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class Age:
    paper: str = "white"  # white, yellow, blue
    turn: float = 0.6  # degrees
    bend: float = 1.5  # pixels by which the paper is uneven
    folds: int = 2
    stains: int = 2
    specks: int = 250
    worn: float = 0.35  # how much ink is lost in places
    noise: float = 5.0
    soft: float = 0.7  # blur of the lens, pixels
    quality: int = 82


def cloud(shape, scale: float, rng) -> np.ndarray:
    """A smooth random field, mean 0, spread 1."""
    h, w = shape
    g = rng.normal(0, 1, (max(int(h / scale), 1) + 4, max(int(w / scale), 1) + 4)).astype(np.float32)
    f = cv2.resize(g, (w, h), interpolation=cv2.INTER_CUBIC)
    return (f - f.mean()) / (f.std() + 1e-6)


def scan(ink: np.ndarray, age: Age, rng: np.random.Generator) -> np.ndarray:
    h, w = ink.shape
    ink = ink.copy()
    # worn ink: thin places everywhere, and some small rubbed patches
    loss = np.clip((cloud((h, w), 60, rng) - 1.0) * 0.6, 0, 1) * age.worn
    grain = np.clip(cloud((h, w), 2.5, rng) - 1.4, 0, 1) * age.worn
    ink *= np.clip(1 - loss - grain, 0.25, 1)
    dark = np.zeros((h, w), np.float32)  # dirt, as a share of the paper's light
    light = np.zeros((h, w), np.float32)
    # folds: a dark line with a light one beside it, the ink broken along it
    for i in range(age.folds):
        upright = (i % 2 == 0) == (rng.random() < 0.8)
        n = w if upright else h
        at = n * (0.5 if i < 2 else rng.uniform(0.2, 0.8)) + rng.normal(0, 12)
        m = h if upright else w
        line = at + np.cumsum(rng.normal(0, 0.12, m)) * 0.5
        d = np.arange(n)[None, :] - line[:, None]
        crease = np.exp(-0.5 * (d / 1.1) ** 2)
        side = np.exp(-0.5 * ((d - 4) / 4.0) ** 2)
        if not upright:
            crease, side = crease.T, side.T
        dark += 0.16 * crease * (0.7 + 0.3 * cloud((h, w), 30, rng))
        light += 0.05 * side
        ink *= 1 - 0.45 * crease
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    for _ in range(age.stains):
        cx, cy, r = rng.uniform(0.05, 0.95) * w, rng.uniform(0.05, 0.95) * h, rng.uniform(110, 330)
        d = np.hypot(xx - cx, yy - cy) + 6 * cloud((h, w), 90, rng)
        if rng.random() < 0.6:  # a cup
            dark += (
                rng.uniform(0.08, 0.2)
                * np.exp(-0.5 * ((d - r) / rng.uniform(3, 8)) ** 2)
                * (0.75 + 0.35 * cloud((h, w), 120, rng)).clip(0.1, 1.3)
            )
        else:
            dark += rng.uniform(0.04, 0.1) / (1 + np.exp(((d - r) / 7).clip(-50, 50)))
    for _ in range(age.specks):
        x, y, r = rng.uniform(0, w), rng.uniform(0, h), rng.gamma(2.0, 0.55)
        cv2.circle(dark, (int(x * 8), int(y * 8)), int(max(r, 0.4) * 8), float(rng.uniform(0.15, 0.7)), -1, cv2.LINE_AA, 3)
    for _ in range(age.specks // 60):  # hairs
        p = np.cumsum(
            np.r_[[[rng.uniform(0, w), rng.uniform(0, h)]], np.cumsum(rng.normal(0, 1.2, (22, 2)), 0) + rng.normal(0, 3, 2)], 0
        )
        cv2.polylines(dark, [np.round(p * 8).astype(np.int32)], False, float(rng.uniform(0.15, 0.4)), 1, cv2.LINE_AA, 3)
    shade = 1 + 0.03 * cloud((h, w), 700, rng) - 0.03 * cloud((h, w), 5, rng) * 0.4
    if age.paper == "blue":
        base, mark = np.array([118, 74, 36], np.float32), np.array([236, 230, 220], np.float32)  # BGR
        base = base[None, None] * (shade * (1 + 0.08 * cloud((h, w), 250, rng)))[..., None]
        a = np.clip(ink * 0.92, 0, 1)[..., None]
        img = base * (1 - a) + mark * a
        img += (dark * 110)[..., None] * np.array([0.8, 0.95, 1.0]) + (light * 60)[..., None]
    else:
        tint = {"white": (240, 244, 246), "yellow": (196, 222, 235)}[age.paper]
        base = np.array(tint, np.float32)[None, None] * shade[..., None]
        mark = np.array([62, 52, 50], np.float32)
        a = np.clip(ink * 0.95, 0, 1)[..., None]
        img = base * (1 - a) + mark * a
        img *= 1 - np.clip(dark, 0, 0.85)[..., None] * np.array([1.25, 1.0, 0.8]).clip(0, 1.2)
        img += (light * 60)[..., None]
    # the paper is not flat, and not straight on the glass
    t = np.radians(age.turn)
    c, s = np.cos(t), np.sin(t)
    k = 1 + rng.normal(0, 0.002)
    dx, dy = xx - w / 2, yy - h / 2
    mx = (c * dx + s * dy) * k + w / 2 + rng.normal(0, 8) + age.bend * cloud((h, w), 500, rng)
    my = (-s * dx + c * dy) * (k + rng.normal(0, 0.001)) + h / 2 + rng.normal(0, 8) + age.bend * cloud((h, w), 500, rng)
    out = cv2.remap(
        np.clip(img, 0, 255).astype(np.float32),
        mx.astype(np.float32),
        my.astype(np.float32),
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(38, 38, 40),
    )
    out = cv2.GaussianBlur(out, (0, 0), age.soft)
    out += rng.normal(0, age.noise, (h, w, 1)) + rng.normal(0, age.noise * 0.35, (h, w, 3))
    return np.clip(out, 0, 255).astype(np.uint8)
