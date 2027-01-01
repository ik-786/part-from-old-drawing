"""Plausible but wrong programs, each one or two edits away from the reference solution.

Each is what a competent implementation looks like when it misses one property of the drawings.
scripts/run_local.py builds every variant from solution/read_drawing.py and requires it to fail.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Wrong:
    name: str
    what: str
    edits: tuple[tuple[str, str], ...]

    def source(self, reference: str) -> str:
        for fixed, broken in self.edits:
            if reference.count(fixed) != 1:
                raise ValueError(f"{self.name}: this is not exactly once in the reference: {fixed}")
            reference = reference.replace(fixed, broken)
        return reference


WRONG = [
    # --- the sheet
    Wrong(
        "always_third_angle",
        "Does not look at the symbol for the projection.",
        (("    return score[0] > score[1]\n", "    return False\n"),),
    ),
    # --- lines
    Wrong(
        "extension_lines_are_edges",
        "Takes the thin lines that cross a view on their way to a number for edges.",
        (("            if q - p > 46:\n", "            if q - p > 4600:\n"),),
    ),
    Wrong(
        "bold_lines_only",
        "Builds the part from the edges that can be seen, and takes no notice of the dashed ones.",
        (
            (
                "        return none, hidden, visible\n",
                "        return np.where(thick, none, 0.0), np.where(thick, hidden, 0.0), visible\n",
            ),
        ),
    ),
    Wrong(
        "three_outlines",
        "The part is what the outlines of the three views have in common.",
        (
            (
                "        self.full = np.vectorize(lambda v: bool(s.value(v)))(full)\n",
                "        g = np.vectorize(lambda v: bool(s.value(v)))(full)\n"
                "        self.full = g.any(axis=0)[None] & g.any(axis=1)[:, None] & g.any(axis=2)[:, :, None]\n",
            ),
        ),
    ),
    # --- numbers
    Wrong(
        "lines_are_right",
        "Measures the drawing, to half a millimetre, instead of believing the numbers.",
        (
            (
                "        f.value, f.sure = best_value(f.label.word, (f.b - f.a) / MM / scale)\n",
                "        f.value, f.sure = round(2 * (f.b - f.a) / MM / scale) / 2, 0.0\n",
            ),
        ),
    ),
    Wrong(
        "between_its_lines",
        "Expects every number between the two lines that it belongs to, also where there is no room for it.",
        ((" - off / 5 - 0.4 - 0.5 * crossed\n", " - off / 5 - 99\n"),),
    ),
    Wrong(
        "no_old_numbers",
        "Does not expect numbers that are crossed out, and looks for the valid one in the middle.",
        (
            ("    return bool(on.any(axis=0).mean() > 0.6 and", "    return bool(on.any(axis=0).mean() > 6.0 and"),
            ("        on[:, i : i + n].any(axis=0).mean() > 0.9 and", "        on[:, i : i + n].any(axis=0).mean() > 9.0 and"),
        ),
    ),
    # --- notes
    Wrong(
        "only_at_the_arrow",
        "3×Ø8 is about the circle at the arrow. The two others get the size that they are drawn with.",
        ((" for _ in range(n.count)]\n", " for _ in range(1)]\n"), ("if r.share < 0.93 and id(r)", "if r.share < 0 and id(r)")),
    ),
    Wrong(
        "depth_as_drawn",
        "Takes the depth of a hole from the lines, not from the note.",
        (
            (
                "        lengths.links[k].append((a, b, real))\n",
                "        lengths.links[k].append((a, b, round(2 * (space.nodes[k][b] - space.nodes[k][a]) / MM / scale) / 2))\n",
            ),
        ),
    ),
    Wrong(
        "all_the_way_through",
        "Every hole goes through the whole part.",
        (("            for a, b in q.spans:\n", "            for a, b in [(order[0], order[-1])] if q.spans else []:\n"),),
    ),
    Wrong(
        "sharp_corners",
        "Forgets the round corners.",
        (
            (
                "        for c in self.bent:\n            a, b = (k for k in range(3) if k != c.axis)\n            ia, ib",
                "        for c in [c for c in self.bent if not c.round]:\n            a, b = (k for k in range(3) if k != c.axis)\n            ia, ib",
            ),
        ),
    ),
    Wrong(
        "outer_corners_only",
        "Rounds outer corners, where material goes, but not inner ones, where it stays.",
        (
            (
                "                if all(f[i, j, layer] != f[(*own, layer)] for i, j in others):\n",
                "                if f[(*own, layer)] and all(f[i, j, layer] != f[(*own, layer)] for i, j in others):\n",
            ),
        ),
    ),
]
