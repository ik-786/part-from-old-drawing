"""Makes the sheets of the task: from the parts in dev/parts.py to the scanned drawings, the points and the answers.

python dev/make_sheets.py                  # all sheets: the examples and the hidden ones
python dev/make_sheets.py valve jaw        # some of them
python dev/make_sheets.py --check          # makes them again and compares them with what is stored
python dev/make_sheets.py --new FOLDER 1   # all parts on other sheets, drawn by other hands; any number
"""

from __future__ import annotations

import argparse
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "fab"), str(ROOT / "dev")]

from make import produce  # noqa: E402
from parts import EXAMPLES, PARTS  # noqa: E402

FIRST = 4000  # the seed of the first part, the others follow


def places(name: str, folder: Path | None = None) -> dict:
    """Where the three files of a sheet belong. Examples have a folder each, all other sheets are side by side."""
    files = ("drawing.jpg", "points.csv", "expected.csv")
    if folder is None and name in EXAMPLES:
        return {f: ROOT / "environment" / "app" / "examples" / name / f for f in files}
    return {f: (folder or ROOT / "tests" / "sheets") / f"{name}_{f}" for f in files}


def make(name: str, seed: int) -> dict:
    """The three files of a sheet."""
    r = produce(PARTS[name], seed)
    points = "x,y,z\n" + "".join(",".join(f"{v:.2f}" for v in p) + "\n" for p in r.points)
    return {
        "drawing.jpg": r.image.tobytes(),
        "points.csv": points.encode(),
        "expected.csv": ("inside\n" + "".join(f"{int(v)}\n" for v in r.inside)).encode(),
    }


def write(name: str, seed: int, to: dict) -> str:
    for file, data in make(name, seed).items():
        to[file].parent.mkdir(parents=True, exist_ok=True)
        to[file].write_bytes(data)
    return f"{name:10} made"


def compare(name: str, seed: int, to: dict) -> str:
    """Empty if everything is as it is stored. Two processors may differ in the last bit of a pixel."""
    files = make(name, seed)
    for file in ("points.csv", "expected.csv"):
        if to[file].read_bytes() != files[file]:
            return f"{name:10} {file} differs"
    old, new = (
        cv2.imdecode(np.frombuffer(d, np.uint8), 1).astype(int) for d in (to["drawing.jpg"].read_bytes(), files["drawing.jpg"])
    )
    off = np.abs(old - new)
    if old.shape != new.shape or off.mean() > 0.5:
        return f"{name:10} drawing.jpg differs by {off.mean():.2f} on average"
    print(f"{name:10} as stored, {off.mean():.3f} on average, {off.max()} at most", flush=True)
    return ""


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("names", nargs="*", choices=[[], *PARTS], metavar="NAME")
    p.add_argument("--check", action="store_true")
    p.add_argument("--new", nargs=2, metavar=("FOLDER", "NUMBER"))
    a = p.parse_args()
    names = a.names or list(PARTS)
    seeds = [FIRST + list(PARTS).index(n) for n in names]
    to = [places(n) for n in names]
    if a.new:
        seeds = [10**6 * int(a.new[1]) + s for s in seeds]
        to = [places(n, Path(a.new[0]).resolve()) for n in names]
    bad = 0
    with ProcessPoolExecutor(os.cpu_count()) as pool:
        for line in pool.map(compare if a.check else write, names, seeds, to):
            if line:
                print(line, flush=True)
            bad += bool(line) and a.check
    return bad


if __name__ == "__main__":
    sys.exit(main())
