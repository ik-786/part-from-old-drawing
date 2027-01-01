"""Verifier: runs /app/read_drawing.py on 20 drawings it has never seen.

The sheets in tests/sheets were drawn and scanned by fab/ in the repository. The truth, expected.csv, comes from the solid body of
the part in a CAD kernel (Open CASCADE), not from the drawing. Only the drawing and the points reach the program. Every
point of every sheet has to be right (tests/check.py).
"""

import os
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from check import check  # noqa: E402

APP = Path(os.environ.get("APP_DIR", "/app"))
PROGRAM = APP / "read_drawing.py"
TIME_LIMIT = float(os.environ.get("TIME_LIMIT", "120"))  # s
JOBS = int(os.environ.get("VERIFIER_JOBS", "2"))
ENV = {**os.environ, **{f"{k}_NUM_THREADS": "1" for k in ("OMP", "OPENBLAS", "MKL")}}
SHEETS = Path(os.environ.get("SHEETS_DIR", HERE / "sheets"))


def names(folder: Path) -> list[str]:
    return sorted(p.name.removesuffix("_drawing.jpg") for p in folder.glob("*_drawing.jpg"))


HIDDEN = names(SHEETS)


def grade(name: str, program: Path = PROGRAM, sheets: Path = SHEETS) -> str | None:
    """Runs the program on one sheet and says what is wrong, if anything."""
    with tempfile.TemporaryDirectory(prefix="sheet_") as tmp:
        case, work = Path(tmp) / "case", Path(tmp) / "work"
        case.mkdir(), work.mkdir()
        for file in ("drawing.jpg", "points.csv"):
            shutil.copy(sheets / f"{name}_{file}", case / file)
        output = work / "output.csv"
        try:
            run = subprocess.run(
                [sys.executable, "-I", str(HERE / "sandbox.py"), str(program), str(case), str(output)],
                capture_output=True,
                text=True,
                timeout=TIME_LIMIT * 2,
                cwd=work,
                env=ENV,
            )
        except subprocess.TimeoutExpired:
            return f"read_drawing.py took more than {TIME_LIMIT:.0f} s"
        if run.returncode:
            return f"read_drawing.py exited with {run.returncode}: {run.stderr[-1500:]}"
        try:
            given = output.read_text()
        except (OSError, ValueError) as e:
            return f"no output: {e!r}"
        return check(given, (sheets / f"{name}_expected.csv").read_text())


@pytest.fixture(scope="session")
def verdicts():
    if not PROGRAM.exists():
        pytest.fail("/app/read_drawing.py does not exist")
    with ThreadPoolExecutor(JOBS) as pool:
        yield {name: pool.submit(grade, name) for name in HIDDEN}


def test_all_sheets_are_here():
    assert len(HIDDEN) == 20


@pytest.mark.parametrize("name", HIDDEN)
def test_sheet(name, verdicts):
    problem = verdicts[name].result()
    assert problem is None, problem
