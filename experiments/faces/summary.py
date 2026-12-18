"""Summarize facecheck CSV files. Distances are percent of the space between the eyes."""

import csv
import sys

import numpy as np

print("file | faces | shape median / 99% / max | mouth 99% | eyelids 99% | pixel mean | pixel peak | over 32 per face")
for path in sys.argv[1:]:
    with open(path) as f:
        rows = list(csv.DictReader(f))
    if not rows:
        print(path, "no faces")
        continue
    v = {k: np.array([float(r[k]) for r in rows]) for k in rows[0]}
    q = lambda k, p: np.percentile(np.abs(v[k]), p)
    print(
        f"{path} | {len(rows)} | {q('shape', 50):.2f} / {q('shape', 99):.2f} / {v['shape'].max():.2f} "
        f"| {q('mouth', 99):.2f} | {q('lids', 99):.2f} | {v['mae'].mean():.3f} | {v['peak'].max():.0f} | {v['over32'].mean():.2f}"
    )
