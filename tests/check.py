"""Compares an answer with the truth."""

from __future__ import annotations


def check(answer: str, truth: str) -> str | None:
    """What is wrong with the answer, or None."""
    got, want = ([line.strip() for line in text.strip().splitlines()] for text in (answer.lstrip("\ufeff"), truth))
    if not got:
        return "the output is empty"
    if got[0].strip('"') != want[0]:
        return f"the header has to be {want[0]}, not {got[0][:100]}"
    got, want = got[1:], want[1:]
    if len(got) != len(want):
        return f"{len(got)} rows, but there are {len(want)} points"
    strange = [k for k, v in enumerate(got, 1) if v not in ("0", "1")]
    if strange:
        return f"row {strange[0]} is {got[strange[0] - 1][:40]!r}, and not 0 or 1"
    wrong = [k for k, (g, w) in enumerate(zip(got, want), 1) if g != w]
    return f"{len(wrong)} of {len(want)} points are wrong, the first is in row {wrong[0]}" if wrong else None
