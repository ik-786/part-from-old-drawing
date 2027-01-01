"""Draws the figures of the README: docs/drawing_to_part.gif and docs/details.jpg. Needs Pillow, and everything that fab/ needs."""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "fab"), str(ROOT / "dev")]

from OCP.BRep import BRep_Tool  # noqa: E402
from OCP.BRepAdaptor import BRepAdaptor_Curve  # noqa: E402
from OCP.BRepMesh import BRepMesh_IncrementalMesh  # noqa: E402
from OCP.GeomAbs import GeomAbs_Shape  # noqa: E402
from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE, TopAbs_REVERSED  # noqa: E402
from OCP.TopExp import TopExp_Explorer  # noqa: E402
from OCP.TopLoc import TopLoc_Location  # noqa: E402
from OCP.TopoDS import TopoDS  # noqa: E402
from parts import PARTS  # noqa: E402
from solid import solid  # noqa: E402

PAPER = (250, 250, 248)


def mesh(shape) -> tuple:
    """Triangles of a body, and its edges as lines."""
    BRepMesh_IncrementalMesh(shape, 0.03, False, 0.06, True)
    triangles, lines = [], []
    e = TopExp_Explorer(shape, TopAbs_FACE)
    while e.More():
        face = TopoDS.Face(e.Current())
        t = BRep_Tool.Triangulation_s(face, TopLoc_Location())
        p = np.array([(q.X(), q.Y(), q.Z()) for q in (t.Node(i + 1) for i in range(t.NbNodes()))])
        for i in range(t.NbTriangles()):
            a, b, c = t.Triangle(i + 1).Get()
            triangles.append(p[[a - 1, c - 1, b - 1] if face.Orientation() == TopAbs_REVERSED else [a - 1, b - 1, c - 1]])
        e.Next()
    e = TopExp_Explorer(shape, TopAbs_EDGE)
    while e.More():
        edge = TopoDS.Edge(e.Current())
        if BRep_Tool.MaxContinuity_s(edge) != GeomAbs_Shape.GeomAbs_C0:  # smooth
            e.Next()
            continue
        c = BRepAdaptor_Curve(edge)
        u = np.linspace(c.FirstParameter(), c.LastParameter(), 40)
        lines.append(np.array([(q.X(), q.Y(), q.Z()) for q in (c.Value(float(v)) for v in u)]))
        e.Next()
    return np.array(triangles), lines


def render(body: tuple, size: tuple, turn: float, lift: float, color=(214, 150, 96)) -> np.ndarray:
    """The body in parallel projection, `turn` and `lift` in degrees. The color is BGR."""
    triangles, lines = body
    k = 2
    w, h = size[0] * k, size[1] * k
    a, b = np.radians(turn), np.radians(lift)
    m = np.array(
        [
            [np.cos(a), 0, np.sin(a)],
            [np.sin(b) * np.sin(a), np.cos(b), -np.sin(b) * np.cos(a)],
            [-np.cos(b) * np.sin(a), np.sin(b), np.cos(b) * np.cos(a)],
        ]
    )
    middle = (triangles.reshape(-1, 3).min(axis=0) + triangles.reshape(-1, 3).max(axis=0)) / 2
    far = np.linalg.norm(triangles.reshape(-1, 3) - middle, axis=1).max()
    s = 0.46 * min(w, h) / far

    def view(p):
        q = (p - middle) @ m.T * s
        return np.stack([w / 2 + q[..., 0], h / 2 - q[..., 1], q[..., 2]], -1)

    depth = np.full((h, w), -1e9)
    img = np.full((h, w, 3), PAPER, float)
    light = np.array([0.25, 0.75, 0.6])
    for t, q in zip(view(triangles), triangles):
        n = np.cross(q[1] - q[0], q[2] - q[0]) @ m.T
        if n[2] <= 0:
            continue
        n /= np.linalg.norm(n)
        x0, y0 = np.floor(t[:, :2].min(axis=0)).astype(int)
        x1, y1 = np.ceil(t[:, :2].max(axis=0)).astype(int) + 1
        yy, xx = np.mgrid[y0:y1, x0:x1]
        d = (t[1, 0] - t[0, 0]) * (t[2, 1] - t[0, 1]) - (t[2, 0] - t[0, 0]) * (t[1, 1] - t[0, 1])
        u = ((xx - t[0, 0]) * (t[2, 1] - t[0, 1]) - (t[2, 0] - t[0, 0]) * (yy - t[0, 1])) / d
        v = ((t[1, 0] - t[0, 0]) * (yy - t[0, 1]) - (xx - t[0, 0]) * (t[1, 1] - t[0, 1])) / d
        z = t[0, 2] + u * (t[1, 2] - t[0, 2]) + v * (t[2, 2] - t[0, 2])
        part = (slice(y0, y1), slice(x0, x1))
        on = (u >= -1e-3) & (v >= -1e-3) & (u + v <= 1 + 1e-3) & (z > depth[part])
        depth[part][on] = z[on]
        img[part][on] = np.clip(np.array(color) * (0.5 + 0.55 * max(float(n @ light), 0)), 0, 255)
    rim = (depth > -1e8).astype(np.uint8)
    img[cv2.morphologyEx(rim, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 0] = (60, 45, 35)
    near = cv2.dilate(depth.astype(np.float32), np.ones((3, 3)))
    img = img.astype(np.uint8).copy()
    for p in lines:
        q = view(p)
        for c, d in zip(q, q[1:]):
            x, y, z = (c + d) / 2
            if 0 <= x < w and 0 <= y < h and z > near[int(y), int(x)] - 1.3 * s:
                cv2.line(
                    img,
                    tuple(np.round(c[:2] * 16).astype(int)),
                    tuple(np.round(d[:2] * 16).astype(int)),
                    (60, 45, 35),
                    2,
                    cv2.LINE_AA,
                    4,
                )
    return cv2.resize(img, size, interpolation=cv2.INTER_AREA)


def turning(name: str, folder: Path, file: Path) -> None:
    """The scan on the left, the part on the right, turning."""
    scan = cv2.imread(str(folder / name / "drawing.jpg"))
    h = 480
    scan = cv2.resize(scan, (round(scan.shape[1] * h / scan.shape[0]), h), interpolation=cv2.INTER_AREA)
    body = mesh(solid(PARTS[name]))
    frames = []
    for i in range(36):
        t = 2 * np.pi * i / 36
        part = render(body, (460, h), 35 + 32 * np.sin(t), 26 + 14 * np.cos(t))
        frames.append(Image.fromarray(np.hstack([scan, np.full((h, 16, 3), PAPER, np.uint8), part])[..., ::-1]))
    palette = frames[0].quantize(200, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)
    out = [f.quantize(palette=palette, dither=Image.Dither.NONE) for f in frames]
    file.parent.mkdir(exist_ok=True)
    out[0].save(file, save_all=True, append_images=out[1:], duration=90, loop=0, optimize=True)


def details(places: list, size: tuple, file: Path) -> None:
    """Pieces of the scans side by side, as they are."""
    tiles = []
    for name, (x, y) in places:
        scan = cv2.imread(str(ROOT / "tests" / "sheets" / f"{name}_drawing.jpg"))
        tiles.append(scan[y : y + size[1], x : x + size[0]])
    gap = np.full((size[1], 14, 3), 255, np.uint8)
    row = lambda q: np.hstack([v for t in q for v in (gap, t)][1:])  # noqa: E731
    top, low = row(tiles[:2]), row(tiles[2:])
    img = np.vstack([top, np.full((14, top.shape[1], 3), 255, np.uint8), low])
    cv2.imwrite(str(file), img, [cv2.IMWRITE_JPEG_QUALITY, 88])


if __name__ == "__main__":
    details(
        [("manifold", (790, 400)), ("yoke", (330, 1560)), ("cover", (2060, 560)), ("carriage", (2130, 440))],
        (620, 420),
        ROOT / "docs" / "details.jpg",
    )
    turning("gland", ROOT / "environment" / "app" / "examples", ROOT / "docs" / "drawing_to_part.gif")
