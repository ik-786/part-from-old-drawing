# part-from-old-drawing

[![CI](https://github.com/ik-786/part-from-old-drawing/actions/workflows/ci.yml/badge.svg)](https://github.com/ik-786/part-from-old-drawing/actions/workflows/ci.yml)
![python](https://img.shields.io/badge/python-3.11-blue) ![format](https://img.shields.io/badge/format-Terminal--Bench%20%2F%20Harbor-lightgrey) ![license](https://img.shields.io/badge/license-MIT-lightgrey)

**All that is left of a machined part is a scan of its drawing: made by hand with a pen, folded, stained, and changed later by writing
new numbers on it without touching the lines. Write a program that reads the drawing and says for any point in space whether there
is metal, for parts that it has never seen.**

An agent benchmark task in the [Terminal-Bench](https://www.tbench.ai/) / Harbor format, from mechanical engineering. The agent
gets a description of how such drawings are made, a chart of the lettering, and four drawings with their answers. Its program is
then run on 20 drawings of other parts by other hands, with 400 points each. All 20 have to be right, in every point.

![A scan and its part](docs/drawing_to_part.gif)

The example `gland`. The drawing is all that the program gets. The round boss is 14 mm high, as the number says. On the paper it measures 18.

**Four examples of four right, twelve sheets of twenty right.** A frontier agent (Opus 5.6) had the task description, the four examples and two hours.
It trained its own small network for the figures from the chart of the lettering, and it let a constraint solver find the solid. It
also wrote its own office for drawings, with other projections, arrows, papers and changed numbers, to test itself: 37 of 40 of its last new sheets were right.

On the 20 drawings of the task it is right on twelve. On the other eight a number, a hole or a step went wrong somewhere, and the
program does not know it. One sheet with a wrong hole is a part for the scrap heap, so the score is 0.

| | points that are wrong | | points that are wrong | | points that are wrong |
|---|---|---|---|---|---|
| `carriage` | **none** | `jaw` | **none** | `slide` | 9 of 400 |
| `coupler` | 8 of 400 | `manifold` | **none** | `stop` | 17 of 400 |
| `cover` | 45 of 400 | `motor` | **none** | `tenon` | **none** |
| `cradle` | **none** | `pedestal` | **none** | `toolpost` | **none** |
| `fixture` | 31 of 400 | `rocker` | **none** | `valve` | **none** |
| `guide` | 12 of 400 | `sensor` | **none** | `wedge` | 67 of 400 |
| `hinge` | 22 of 400 | | | `yoke` | **none** |

## Why it is hard

Nearly every step is a known problem. But one number that is read wrongly, or given to the wrong two lines, moves a face, and a
sheet has some twenty of them. Nothing in the output says so.

![Details of four scans](docs/details.jpg)

- **The lines lie, the numbers do not.** Parts were changed without drawing them again. Above on the left, two holes are 25 mm
  apart, but the lines are as far apart as 34 mm on the paper, and nothing marks that. Who measures gets a wrong part. Who reads
  a number cannot check it with a ruler either.
- **A number says little about where it belongs.** On the blueprint, `4.0` stands between the lines of two small holes. But it is the
  distance from the upper one to the large hole: the arrows come from outside, and the number has slipped to where there is room.
- **Most lines are no edges.** Extension lines run right through the views, as straight and as thin as they can be, and
  lines to notes cross everything. Below on the right, half of the edges are dashed, behind the material, and where two edges fall on one line, one of
  them is not drawn at all.
- **Three flat pictures, one body.** Which blocks are full has to explain every line in all three views, and every gap where
  there is none. On paper that is uneven, the views do not fit to each other exactly either.
- **Every draughtsman has his own hand**: first angle projection or third, arrows, strokes or dots, 22.5 or 22,5, numbers that are turned or
  not, above the line or in it, two or three shapes for most figures. The four examples do not show all of it, the specification
  tells the rest.

## How the answers are known

1. Every part is defined by blocks, corners, holes and bosses ([`dev/parts.py`](dev/parts.py)). The CAD kernel
   [Open CASCADE](https://dev.opencascade.org/) makes a solid body of it. The stored answers are what the kernel says about the
   points, and the definition of the part has to agree at every one of them.
2. The views come from the same kernel, with its algorithm for hidden lines. But they are views of an *older version* of the part,
   in which a few distances and a diameter were different. [`fab/draft.py`](fab/draft.py) chooses dimensions and notes, finds room for
   them, and writes the numbers of the real part.
3. [`fab/lettering.py`](fab/lettering.py), [`fab/plot.py`](fab/plot.py) and [`fab/scan.py`](fab/scan.py) are the hand, the pen and
   the decades in the archive.
4. Another program looks at what was put on the paper ([`dev/check_sheets.py`](dev/check_sheets.py), repeated in CI). A SAT solver
   looks for a second arrangement of full and empty blocks with the same three views, and finds none for any of the sheets. And
   the numbers and notes lead from one corner of the part to every face, end and centre along each axis: none is missing, none
   can be worked out from others, and all lead to the right places.
5. No point is nearer than 0.2 mm to a face, and five out of six lie less than half a millimetre from one, half of these on either side.

## The sheets

| | part | holes and bosses | corners round or cut | numbers and notes | not as drawn | marked as such | projection | scale | dimension lines end in | paper |
|---|---|---|---|---|---|---|---|---|---|---|
| [`angle`](environment/app/examples/angle/drawing.jpg) (example) | angle bracket | 3 | 4 | 18 | 3 | 2 | first angle | 1:1 | open arrows | white |
| [`clevis`](environment/app/examples/clevis/drawing.jpg) (example) | clevis end | 3 | 2 | 16 | 3 | 3 | third angle | 2:1 | arrows | white |
| [`keeper`](environment/app/examples/keeper/drawing.jpg) (example) | latch keeper | 2 | 4 | 16 | 2 | 2 | third angle | 1:1 | arrows | white |
| [`gland`](environment/app/examples/gland/drawing.jpg) (example) | gland plate | 4 | 4 | 18 | 9 | 1 | first angle | 1:1 | arrows | white |
| [`pedestal`](tests/sheets/pedestal_drawing.jpg) | bearing pedestal | 6 | 2 | 22 | 6 | 0 | third angle | 1:1 | dots | white |
| [`toolpost`](tests/sheets/toolpost_drawing.jpg) | tool post block | 5 | 2 | 19 | 6 | 0 | third angle | 1:1 | arrows | white |
| [`slide`](tests/sheets/slide_drawing.jpg) | cross slide | 5 | 1 | 22 | 5 | 1 | third angle | 1:1 | dots | yellow |
| [`manifold`](tests/sheets/manifold_drawing.jpg) | manifold block | 6 | 2 | 23 | 5 | 2 | first angle | 1:1 | dots | white |
| [`hinge`](tests/sheets/hinge_drawing.jpg) | hinge leaf | 5 | 4 | 19 | 3 | 3 | third angle | 1:1 | open arrows | white |
| [`motor`](tests/sheets/motor_drawing.jpg) | motor foot | 5 | 3 | 23 | 8 | 8 | first angle | 1:1 | arrows | yellow |
| [`jaw`](tests/sheets/jaw_drawing.jpg) | vice jaw | 5 | 2 | 21 | 3 | 0 | third angle | 1:1 | strokes | white |
| [`guide`](tests/sheets/guide_drawing.jpg) | guide rail end | 4 | 1 | 20 | 6 | 2 | third angle | 1:1 | arrows | white |
| [`cover`](tests/sheets/cover_drawing.jpg) | gearbox cover | 7 | 8 | 22 | 7 | 0 | first angle | 1:1 | arrows | blueprint |
| [`tenon`](tests/sheets/tenon_drawing.jpg) | tenon block | 4 | 2 | 23 | 4 | 4 | first angle | 1:1 | arrows | yellow |
| [`stop`](tests/sheets/stop_drawing.jpg) | adjustable stop | 3 | 3 | 20 | 3 | 3 | third angle | 2:1 | dots | yellow |
| [`yoke`](tests/sheets/yoke_drawing.jpg) | shift yoke | 5 | 6 | 21 | 6 | 6 | first angle | 1:1 | arrows | white |
| [`valve`](tests/sheets/valve_drawing.jpg) | valve seat body | 5 | 2 | 22 | 7 | 2 | first angle | 1:1 | arrows | white |
| [`carriage`](tests/sheets/carriage_drawing.jpg) | carriage saddle | 5 | 4 | 27 | 10 | 1 | third angle | 1:1 | arrows | white |
| [`fixture`](tests/sheets/fixture_drawing.jpg) | fixture plate | 6 | 2 | 24 | 6 | 6 | third angle | 1:1 | open arrows | yellow |
| [`rocker`](tests/sheets/rocker_drawing.jpg) | rocker support | 5 | 2 | 18 | 3 | 3 | first angle | 1:1 | strokes | white |
| [`sensor`](tests/sheets/sensor_drawing.jpg) | sensor housing | 4 | 2 | 23 | 5 | 0 | first angle | 1:1 | arrows | white |
| [`coupler`](tests/sheets/coupler_drawing.jpg) | rail coupler | 5 | 2 | 21 | 8 | 8 | third angle | 1:1 | strokes | blueprint |
| [`wedge`](tests/sheets/wedge_drawing.jpg) | wedge clamp | 3 | 2 | 20 | 8 | 2 | third angle | 1:1 | dots | white |
| [`cradle`](tests/sheets/cradle_drawing.jpg) | pipe cradle | 6 | 3 | 30 | 9 | 0 | first angle | 1:1 | strokes | blueprint |

On the 24 sheets together 135 distances are not as they are drawn, and nothing marks 76 of them.

[`SPEC.md`](environment/app/docs/SPEC.md) tells the agent all that can be relied on: the sheet, what parts are made of, the views,
the lines, the numbers and which of them are valid, the notes, the files and the grading.
[`letters.png`](environment/app/docs/letters.png) shows every figure in all its shapes.

## The reference solution

[`solution/read_drawing.py`](solution/read_drawing.py) needs numpy, scipy, OpenCV and OR-Tools, and about half a minute per sheet.

1. **The sheet.** Ink without paper and stains, straight by its frame, then flat: a smooth shift of the whole sheet after which
   all long lines are straight, and level or upright. The width of every line says which pen drew it.
2. **Letters.** A small reader learns, each time it starts, from the shapes on the chart, in many hands and slants. A
   grammar of numbers and notes finds the most probable words, and keeps the second best readings as well: the drawing may decide
   later. Where the ink is worn, or a figure touches a line, looks with other thresholds decide together.
3. **Numbers to lines.** For every number all pairs of extension lines around it are compared: dimension line, arrows and from which side they
   come, the middle, an old number beside it, where extension lines end, and whether the number is at least possible. Every distance
   is given once, so the numbers of an axis never close a ring. One that does has the wrong lines, and a clear number that is left
   over has to belong somewhere.
4. **From paper to space.** All places along the three axes, seen in up to three views, become one list. The real distances
   follow from the numbers alone.
5. **Round things.** Circles and arcs are looked for where the numbers say that something is, and the lines of the notes
   are followed to them. Depths follow from where both outlines are seen from the side.
6. **Full or empty.** Every piece of every plane in every view costs something if it is said to be empty, dashed or bold. The
   CP-SAT solver of OR-Tools finds the blocks that explain all lines at once with the least cost.

## Validation

The reference scores 1, an empty submission 0. Twelve wrong programs, each of them the reference with one or two small edits
([`validation/wrong_solutions.py`](validation/wrong_solutions.py)), all score 0. CI runs all of them on all sheets, and lets them
take longer than the verifier would.

| program | what it misses | sheets that are right |
|---|---|---|
| the reference | | 20 of 20 |
| `always_third_angle` | Does not look at the symbol for the projection. | 12 |
| `extension_lines_are_edges` | Takes the thin lines that cross a view on their way to a number for edges. | 17 |
| `bold_lines_only` | Builds the part from the edges that can be seen, and takes no notice of the dashed ones. | 3 |
| `three_outlines` | The part is what the outlines of the three views have in common. | 12 |
| `lines_are_right` | Measures the drawing, to half a millimetre, instead of believing the numbers. | 0 |
| `between_its_lines` | Expects every number between the two lines that it belongs to, also where there is no room for it. | 1 |
| `no_old_numbers` | Does not expect numbers that are crossed out, and looks for the valid one in the middle. | 12 |
| `only_at_the_arrow` | 3×Ø8 is about the circle at the arrow. The two others get the size that they are drawn with. | 17 |
| `depth_as_drawn` | Takes the depth of a hole from the lines, not from the note. | 16 |
| `all_the_way_through` | Every hole goes through the whole part. | 2 |
| `sharp_corners` | Forgets the round corners. | 6 |
| `outer_corners_only` | Rounds outer corners, where material goes, but not inner ones, where it stays. | 15 |

The reference is right on all 24 sheets of the task, but it is not perfect, and it was corrected with five of these sheets and some
six hundred others. So here is a test with sheets that it had never seen: all 24 parts eight times more, on other paper, by other hands
(the workflow "More sheets", numbers 11 to 18). It was right on 184 of 192.

## Layout

```text
instruction.md                  the task statement the agent sees
task.toml                       metadata and limits
environment/Dockerfile          python:3.11-slim with numpy, scipy, Pillow, OpenCV and OR-Tools
environment/app/docs/           SPEC.md, and the chart of the letters
environment/app/examples/       four sheets with their answers
solution/read_drawing.py        reference solution (oracle)
tests/sheets/                   the 20 hidden sheets with their answers
tests/test_outputs.py           runs and grades
tests/check.py                  compares an answer with the truth
tests/sandbox.py                the case, the standard library and five packages, nothing else; one core
fab/                            the drawing office: parts, CAD kernel, views, dimensions, lettering, pen, paper, scanner
validation/wrong_solutions.py   the wrong programs, as exact edits of the reference
dev/                            the 24 parts, makes and checks the sheets, chart of the letters, figures
scripts/run_local.py            runs the task, the wrong programs and other sheets without Docker
```

## Running it

With Docker:

```bash
docker build -t task-env environment
# reference solution, expect 1
docker run --rm -v "$PWD/tests:/tests" -v "$PWD/solution:/solution" task-env \
  bash -c "bash /solution/solve.sh && bash /tests/test.sh; cat /logs/verifier/reward.txt"
# no program, expect 0
docker run --rm -v "$PWD/tests:/tests" task-env bash -c "bash /tests/test.sh; cat /logs/verifier/reward.txt"
```

Without Docker (Python 3.11, numpy, scipy, Pillow, OpenCV, OR-Tools, pytest), from the repository root:

```bash
python solution/read_drawing.py environment/app/examples/clevis output.csv
python scripts/run_local.py --oracle
python scripts/run_local.py --solution my_program.py
# with cadquery-ocp and python-sat as well:
python dev/make_sheets.py --check valve                    # from the CAD kernel to the scan again, and compare
python dev/check_sheets.py                                 # one answer for every sheet
python dev/make_sheets.py --new sheets 7                   # all parts on other paper, by other hands ...
python scripts/run_local.py --score my_program.py sheets   # ... and how a program does on them
```

## Notes

- The answers are public in this repository, so the 20 sheets suit demonstration and agent development. For a private benchmark let
  `dev/make_sheets.py --new` draw others, and add parts to `dev/parts.py`.
- The drawings are synthetic. Real archives have threads, sections, slanted faces, castings with radii everywhere, and handwriting that
  nobody can read. What the task keeps is the core of the work: lines that are only half of the truth, numbers that
  have to find their place, and a body that has to fit all of it.

## License

MIT
