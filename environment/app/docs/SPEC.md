# The drawings

Every case is one machined part on one sheet, drawn by hand with a pen, changed later by someone else, kept in an
archive for decades, and scanned. This file says what can be relied on.

## The sheet

- A3, landscape, scanned with 200 dots per inch: 3307 × 2339 pixels, colour, JPEG.
- The paper is white or yellow, or it is a blueprint, with white lines on blue.
- The sheet lay a little crooked on the glass (up to 2 degrees), and it is not quite flat. Beyond its edges the scan is dark.
- There may be folds, stains, rings of cups, specks, hairs, and places where the ink is worn and thin. No number, arrow or line
  that is needed is lost in them.
- A frame runs around the sheet, with short ticks outside it. The title block is in its lower right corner: name of the part,
  company, drawing number, scale, the symbol for the projection, material, who drew it.
- The scale is 1:1 or 2:1. A 2:1 drawing is twice as large as the part. The numbers on it are the real sizes.

## The part

- All sizes are in millimetres, and all of them are multiples of 0.5 mm.
- It is made of rectangular blocks, added and cut away, with all edges along three axes.
- Some corners of its outline are changed along one axis. A corner may be rounded: a quarter of a circle that touches both sides.
  Or it may be cut off straight. This is true for outer corners, where material is taken away, and for inner corners, where
  material stays. It happens wherever along the axis there is a corner at that place, over its full length.
- Round holes along one of the axes, with flat ends. Each of them lies completely inside the material, along its whole length.
  Two holes may follow each other on the same axis with different diameters. Apart from that, holes do not meet.
- Round bosses along one of the axes, that stand free on a face.
- There are no threads, no slanted holes, no fillets along other directions, and nothing else.

## The views

There are always three: the front view, one from above or from below, and one from the right or from the left. They are in line
with each other. Where they stand on the paper depends on the projection, as usual:

| | third angle | first angle |
|---|---|---|
| the view from above is | above the front view | below it |
| the view from below is | below it | above it |
| the view from the right is | to the right of it | to the left of it |
| the view from the left is | to the left of it | to the right of it |

The front view is the one in the corner: the two others are beside it and above or below it. Which projection was used is said
by the symbol in the title block, a cone that is cut off, in two views. In third angle projection the two circles are on the
side of its narrow end, in first angle projection on the side of its wide end.

- **Bold lines** are edges that can be seen from that side, and **dashed lines** are edges behind the material. Where both fall on
  one line, only the bold one is drawn. A dash is at most about 5 mm long on the paper.
- Where a round corner goes over into a flat face there is no edge, and no line.
- **Thin lines with long and short dashes** run through the middle of everything round, a little beyond it on both sides.
  Holes that lie one behind the other share one.
- Everything else is **thin and solid**: dimension lines, the extension lines that lead to them, and the lines to notes. Extension lines
  may cross a view.
- The three views are complete. Together with the numbers they leave only one possible part.

## The numbers

**Where a number and a line do not agree, the number is right.** Parts were changed without drawing them again: somebody wrote a
new number, and the lines stayed as they were. Any distance or diameter may be drawn up to 30 % too short or 40 % too long, and the
sheet does not say where. Some of these numbers are underlined, some stand beside the old one, which is crossed out. Most of them are not
marked at all. The change never turns the part into another one: the same faces and holes are still there, in the same order.

- The ends of a dimension line have arrows (filled or open), strokes or dots. Its number stands above the line or in a gap of it.
  Where there is no room, the number stands beside it, and arrows point from outside.
- Numbers of upright dimensions are turned by 90 degrees and read from the right, or they stand upright like all the others.
- The decimal sign is a point or a comma. Some draughtsmen write 40.0 for 40.
- `42±0.1` is 42. Tolerances do not change a size, and after ± there is always 0.05, 0.1 or 0.2, as the only exception
  from the rule of 0.5 mm.
- A number that is crossed out is not valid. The valid one stands to the left of it, or above it if the number stands upright in
  an upright dimension. A number that is turned has the old one further on in its own direction of writing.
- An extension line starts at the view, beside the edge or the centre that it belongs to. Dimensions measure between faces and centres.
- **Every distance is given exactly once.** From the numbers and notes of a sheet the place of every face, every
  end of a hole and every centre follows along its axis, and no number can be worked out from others.

## The notes

A note has a line with an arrow that points to what it is about: to the circle, to the arc or to the cut.

| | |
|---|---|
| `Ø8` | the diameter of a hole or a boss |
| `3×Ø8` | the same for three of them, all in this view and all of this size. The arrow points to one of them. |
| `Ø8↧12` or `Ø8×12 DEEP` | the hole is 12 mm deep. This depth is given nowhere else. |
| `Ø20H7`, `Ø20H8` | a fit, which does not change the size |
| `R6`, `4×R6` | round corners with that radius |
| `C3`, `2×C3` | corners cut off at 45 degrees, 3 mm along both sides. The distance is given nowhere else. |

- A hole without a depth has its ends where the views show them, and those faces have numbers of their own.
- Every diameter and every radius of a round corner is in a note, once for all that are equal in that view. Corners that are
  cut off in another way than C have dimensions instead.

`letters.png` shows all letters and figures of the numbers and notes, with all shapes that they have, each of them upright and
slanted. Every draughtsman has one shape for
each of them, his own slant and an unsteady hand. The words in the title block use other letters, too.

## The points

x points to the right in the front view, y up, and z out of the paper towards the reader of the front view. The part lies between
0 and its length, height and depth: the lower left corner of the front view is x = 0, y = 0, and z = 0 is the face at the
back.

`points.csv` has the columns `x,y,z`, in millimetres, one point per row. Some points are outside, and some of these beyond the size
of the part. No point is nearer than 0.2 mm to any face of the real part.

## The program

```
python /app/read_drawing.py CASE_DIR OUTPUT.csv
```

- `CASE_DIR` has `drawing.jpg` and `points.csv`.
- The output is a CSV file with the header `inside` and one row for every point, in the same order: `1` where there is material, `0`
  where there is none.
- A single file, Python 3.11 and nothing but the standard library, numpy, scipy, Pillow, OpenCV and OR-Tools. It may read its own file and
  the case, and write into the working directory. Other files, processes and the network are refused.
- It may take 120 seconds of one core for a sheet.

## Grading

The program is run on 20 other sheets, with 400 points each. All of them are other parts, drawn by other hands. A sheet is right if
all of its points are right. The task is solved if all 20 sheets are right.
