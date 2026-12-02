"""Measure handwriting-recognition accuracy (fills REPORT.md Section 6).

Put your test images in a folder (e.g. eval/) together with labels.csv:

    filename,expected
    img01.png,3*y^2
    img02.png,2*x + 3 = 11

Run:  python eval_ocr.py eval/
A reading counts as correct when it is mathematically identical to the
expected text (so 3*y**2 and 3y^2 both match).
"""
import csv
import sys
from pathlib import Path

import sympy as sp

import ocr
from solver import parse


def _same(a, b):
    def side(t):
        if "=" in t:
            l, r = t.split("=", 1)
            return sp.expand(parse(l) - parse(r))
        return sp.expand(parse(t))
    try:
        d = sp.simplify(side(a) - side(b))
        if d == 0:
            return True
        # an equation and its negation (sides swapped) are the same
        return sp.simplify(side(a) + side(b)) == 0 and "=" in a
    except Exception:
        return False


def main(folder):
    folder = Path(folder)
    rows = list(csv.DictReader(open(folder / "labels.csv", encoding="utf-8")))
    ok = 0
    for row in rows:
        path = folder / row["filename"]
        if not path.exists():
            print(f"MISSING {row['filename']} (counted as wrong)")
            continue
        res = ocr.recognize(path.read_bytes())
        got = res.text
        good = bool(got) and _same(got, row["expected"])
        ok += good
        print(f"{'OK ' if good else 'BAD'} {row['filename']:<18} "
              f"expected={row['expected']!r:<24} got={got!r} "
              f"[{res.engine or res.error}]")
    print(f"\nAccuracy: {ok}/{len(rows)} = {100 * ok / max(1, len(rows)):.0f}%")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1])
