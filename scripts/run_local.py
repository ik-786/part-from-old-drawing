"""Runs the task's verifier on this machine, without Docker.

    python scripts/run_local.py --oracle              # reference solution, expect reward 1
    python scripts/run_local.py --null                # no program, expect reward 0
    python scripts/run_local.py --wrong NAME          # reference with one mistake, expect reward 0
    python scripts/run_local.py --solution FILE       # any candidate program
    python scripts/run_local.py --examples FILE       # any program on the four examples

    python scripts/run_local.py --matrix [NAME ...]   # which sheet catches which wrong program
    python scripts/run_local.py --score FILE FOLDER   # any program on other sheets, made by dev/make_sheets.py --new

It mirrors the container layout in a scratch directory (APP_DIR, TESTS_DIR, LOGS_DIR). The reference takes about twenty seconds of
one core for every sheet.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "validation"), str(ROOT / "tests")]
import test_outputs  # noqa: E402
import wrong_solutions  # noqa: E402
from check import check  # noqa: E402
from test_outputs import HIDDEN, grade, names  # noqa: E402

REFERENCE = ROOT / "solution" / "read_drawing.py"
JOBS = os.cpu_count() or 1


def reward(program: Path | None, oracle: bool = False) -> int:
    """The verifier's verdict on a program."""
    with tempfile.TemporaryDirectory(prefix="drawing_task_") as tmp:
        tmp = Path(tmp)
        app, tests, logs = tmp / "app", tmp / "tests", tmp / "logs"
        shutil.copytree(ROOT / "environment" / "app", app)
        shutil.copytree(ROOT / "tests", tests)
        env = {
            **os.environ,
            "APP_DIR": str(app),
            "TESTS_DIR": str(tests),
            "LOGS_DIR": str(logs),
            "VERIFIER_JOBS": str(JOBS),
            "PATH": f"{Path(sys.executable).parent}{os.pathsep}{os.environ['PATH']}",
        }
        if oracle:
            subprocess.run(["bash", str(ROOT / "solution" / "solve.sh")], env=env, check=True)
        elif program:
            shutil.copy(program, app / "read_drawing.py")
        print(subprocess.run(["bash", str(tests / "test.sh")], env=env, capture_output=True, text=True).stdout[-6000:])
        return int((logs / "reward.txt").read_text().strip())


def points(problem: str | None) -> str:
    """How many points are wrong: nothing, a number, or `broken`."""
    if problem is None:
        return ""
    return problem.split()[0] if "points are wrong" in problem else "broken"


def matrix(wanted: list[str]) -> int:
    """Every wrong program on every sheet: the reference has to be right on all of them, every other program has to be wrong
    somewhere, and broken nowhere. Some of them search for longer than the verifier allows. What counts here is their answer, so they
    get more time."""
    test_outputs.TIME_LIMIT = 900
    test_outputs.ENV["TIME_LIMIT"] = "900"
    programs = {"reference": REFERENCE.read_text()} | {
        w.name: w.source(REFERENCE.read_text()) for w in wrong_solutions.WRONG if w.name in wanted or not wanted
    }
    print("| program | right | " + " | ".join(HIDDEN) + " |\n|---|---" + "|---" * len(HIDDEN) + "|")
    problems = 0
    with tempfile.TemporaryDirectory(prefix="programs_") as tmp, ThreadPoolExecutor(JOBS) as pool:
        verdicts = {}
        for name, source in programs.items():
            file = Path(tmp) / f"{name}.py"
            file.write_text(source)
            verdicts[name] = [pool.submit(grade, sheet, file) for sheet in HIDDEN]
        for name, results in verdicts.items():
            found = [points(r.result()) for r in results]
            print(f"| `{name}` | {found.count('')} | {' | '.join(found)} |", flush=True)
            for r in results:
                if points(r.result()) == "broken":
                    print(r.result(), file=sys.stderr)
            problems += "broken" in found or (set(found) != {""}) == (name == "reference")
    return problems


def examples(program: Path) -> int:
    """How many examples are wrong."""
    bad = 0
    for folder in sorted((ROOT / "environment" / "app" / "examples").iterdir()):
        with tempfile.TemporaryDirectory(prefix="example_") as tmp:
            output = Path(tmp) / "output.csv"
            run = subprocess.run([sys.executable, str(program), str(folder), str(output)], capture_output=True, text=True)
            problem = run.stderr[-1500:] if run.returncode else check(output.read_text(), (folder / "expected.csv").read_text())
        print(f"{folder.name:12} {problem or 'right'}", flush=True)
        bad += problem is not None
    return bad


def score(program: Path, folder: Path) -> int:
    """How many sheets of a folder are right."""
    sheets, right = names(folder), 0
    with ThreadPoolExecutor(JOBS) as pool:
        for name, problem in zip(sheets, pool.map(lambda n: grade(n, program, folder), sheets)):
            right += problem is None
            print(f"{name:12} {problem or 'right'}", flush=True)
    print(f"{right} of {len(sheets)} right")
    return 0


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = p.add_mutually_exclusive_group(required=True)
    everything = [w.name for w in wrong_solutions.WRONG]
    g.add_argument("--oracle", action="store_true")
    g.add_argument("--null", action="store_true")
    g.add_argument("--wrong", choices=everything)
    g.add_argument("--solution", type=Path)
    g.add_argument("--examples", type=Path, metavar="FILE")
    g.add_argument("--matrix", nargs="*", metavar="NAME", choices=everything)
    g.add_argument("--score", nargs=2, type=Path, metavar=("FILE", "FOLDER"))
    a = p.parse_args()
    if a.matrix is not None:
        return matrix(a.matrix)
    if a.examples:
        return examples(a.examples.resolve())
    if a.score:
        return score(*(x.resolve() for x in a.score))
    if a.wrong:
        with tempfile.TemporaryDirectory(prefix="wrong_") as tmp:
            file = Path(tmp) / "read_drawing.py"
            file.write_text(next(w for w in wrong_solutions.WRONG if w.name == a.wrong).source(REFERENCE.read_text()))
            got, want = reward(file), 0
    else:
        got, want = reward(a.solution, a.oracle), None if a.solution else int(a.oracle)
    print(f"reward: {got}")
    return 0 if want is None or got == want else 1


if __name__ == "__main__":
    sys.exit(main())
