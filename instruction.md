# Read an old machine drawing

A machined part, known only from a scan of its drawing: three views, made with a pen decades ago, folded, stained,
copied on blue paper, and changed later by writing new numbers on it. Someone wants to make the part again and needs to know
where it has material.

Write `/app/read_drawing.py`, a program that finds out:

```
python /app/read_drawing.py CASE_DIR OUTPUT.csv
```

It gets the scan, `drawing.jpg`, and a list of points in space, `points.csv`, and says for every point whether it is inside the
part.

- `/app/docs/SPEC.md` describes the drawings, what the lines, numbers and notes mean, which of them are right where they do not
  agree, the files, the output and the grading. `/app/docs/letters.png` shows how the figures are written.
- `/app/examples` has four drawings, each with the correct answer in `expected.csv`.

Your program will be run on 20 drawings of other parts by other hands, with 400 points each. Many points are only a few tenths of
a millimetre from a face, so one number that is read wrongly, or given to the wrong lines, is enough to lose the sheet. All 20
have to be right, in every point.

Use a single file, Python 3.11, and nothing but the standard library, numpy, scipy, Pillow, OpenCV and OR-Tools. A run may take 120
seconds on one core.
