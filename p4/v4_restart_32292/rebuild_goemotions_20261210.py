"""Rebuild GoEmotions files after the loss of container 31109 (2026-12-10).
raw_all: goemotions_1..3.csv joined with csv.writer defaults (reproduces the recorded sha256 a8ff69aa...).
single_sub400: documented rule (P3-K prereg: single-label rows, <= 400 per label, seed 20261124), columns text,label
(label = name of the single positive label), rows in raw order; reproduces the recorded sha256 4cc10fcb... exactly."""
import csv, numpy as np
L = ("admiration amusement anger annoyance approval caring confusion curiosity desire disappointment disapproval disgust "
     "embarrassment excitement fear gratitude grief joy love nervousness optimism pride realization relief remorse sadness "
     "surprise").split() + ["neutral"]
rows, hdr = [], None
for i in (1, 2, 3):
    r = list(csv.reader(open(f"dl/goemotions_{i}.csv", encoding="utf-8", newline="")))
    hdr, rows = r[0], rows + r[1:]
with open("goemotions/goemotions_raw_all.csv", "w", encoding="utf-8", newline="") as f:
    w = csv.writer(f); w.writerow(hdr); w.writerows(rows)
ix = [hdr.index(n) for n in L]
M = np.array([[int(float(r[j])) for j in ix] for r in rows])
keep = np.flatnonzero(M.sum(1) == 1); lab = M[keep].argmax(1)
rng = np.random.default_rng(20261124); sel = []
for c in range(len(L)):
    idx = keep[lab == c]
    sel += sorted(rng.choice(idx, min(400, len(idx)), replace=False).tolist())
sel = sorted(sel)
with open("goemotions/goemotions_single_sub400.csv", "w", encoding="utf-8", newline="") as f:
    w = csv.writer(f); w.writerow(["text", "label"])
    w.writerows([rows[i][hdr.index("text")], L[int(M[i].argmax())]] for i in sel)
print("rows", len(rows), "sub400", len(sel))
