#!/usr/bin/env python3
"""
build_goemo_confirm.py - text set for the confirmatory run (prereg v5 draft, 2026-12-14).
From the GoEmotions raw file (one row per rater annotation), keep rows with exactly one positive label
among the 27 emotions + neutral, drop every text that appears in the pilot file goemotions_single_sub400.csv,
drop duplicate texts (a text is kept once, and only if all its single-label rows agree on the label),
then sample up to 400 texts per label with a fixed seed. Labels with fewer than 50 texts are reported.
Writes a NEW file (never overwrites): goemotions_single_confirm_v5.csv (text,label) + a JSON summary.
"""
from __future__ import annotations

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

D = Path("/root/aiemo/p3/data/goemotions")
OUT = D / "goemotions_single_confirm_v5.csv"
LABELS = ["admiration", "amusement", "anger", "annoyance", "approval", "caring", "confusion", "curiosity",
          "desire", "disappointment", "disapproval", "disgust", "embarrassment", "excitement", "fear",
          "gratitude", "grief", "joy", "love", "nervousness", "optimism", "pride", "realization", "relief",
          "remorse", "sadness", "surprise", "neutral"]
SEED, CAP, MIN_N = 20261217, 400, 50


def main() -> None:
    assert not OUT.exists(), f"{OUT} exists; refusing to overwrite"
    pilot = {r["text"] for r in csv.DictReader(open(D / "goemotions_single_sub400.csv", encoding="utf-8"))}
    labs = defaultdict(set)
    for r in csv.DictReader(open(D / "goemotions_raw_all.csv", encoding="utf-8")):
        on = [l for l in LABELS if r.get(l) == "1"]
        if len(on) == 1 and r["text"] not in pilot:
            labs[r["text"]].add(on[0])
    by = defaultdict(list)
    for t, s in labs.items():
        if len(s) == 1:
            by[next(iter(s))].append(t)
    rng = np.random.default_rng(SEED)
    rows, summary = [], {"seed": SEED, "cap": CAP, "available": {}, "used": {}, "excluded_lt_min": []}
    for l in LABELS:
        pool = sorted(by[l])
        summary["available"][l] = len(pool)
        if len(pool) < MIN_N:
            summary["excluded_lt_min"].append(l)
            continue
        pick = pool if len(pool) <= CAP else [pool[i] for i in sorted(rng.choice(len(pool), CAP, replace=False))]
        summary["used"][l] = len(pick)
        rows += [(t, l) for t in pick]
    with open(OUT, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["text", "label"]); w.writerows(rows)
    (D / "goemotions_single_confirm_v5.summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary), file=sys.stderr)


if __name__ == "__main__":
    main()
