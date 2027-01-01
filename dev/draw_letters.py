"""Draws environment/app/docs/letters.png: every letter and figure of the numbers and notes, in all shapes that it has."""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "fab"))
from lettering import G  # noqa: E402

LETTERS = "0123456789.,±Ø×RCH↧DEP"
SIZE, CELL, ROW = 64, 92, 128  # the height of a figure; room for every shape; distance of two rows


def draw(img: np.ndarray, strokes: list, x: float, y: float, slant: float) -> None:
    for s in strokes:
        p = np.array(s, float)
        q = np.c_[x + SIZE * (p[:, 0] + slant * p[:, 1]), y - SIZE * p[:, 1]]
        cv2.polylines(img, [np.round(q * 16).astype(np.int32)], False, (40, 40, 40), 6, cv2.LINE_AA, 4)


def main() -> None:
    columns = 4
    most = max(len(G[c]) for c in LETTERS)
    wide = 30 + most * 2 * CELL + 30
    rows = -(-len(LETTERS) // columns)
    img = np.full((rows * ROW + 20, columns * wide, 3), 255, np.uint8)
    for i, c in enumerate(LETTERS):
        x0, y0 = (i // rows) * wide, (i % rows) * ROW
        cv2.line(img, (x0 + 12, y0 + ROW), (x0 + wide - 24, y0 + ROW), (215, 215, 215), 1)
        for j, (_, strokes) in enumerate(G[c]):
            for k, slant in enumerate((0.0, 0.27)):
                draw(img, strokes, x0 + 30 + (2 * j + k) * CELL, y0 + 102, slant)
    file = ROOT / "environment" / "app" / "docs" / "letters.png"
    file.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(file), cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), [cv2.IMWRITE_PNG_COMPRESSION, 9])


if __name__ == "__main__":
    main()
