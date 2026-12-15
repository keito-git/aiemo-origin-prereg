#!/usr/bin/env python3
"""analyze_stage7_delta.py - pilot data only: error ratios behind the v7 H2 margin (delta).
lincal leave-one-label-out MSE (units of bank SD) per family; E/S, T/S and random 27-label subsets of S.
Usage (from this directory): python analyze_stage7_delta.py
"""
import json, sys
import numpy as np
sys.path.insert(0, ".")
from analyze_stage7 import MODELS, feats
rdir = "results"
for key, L in MODELS.items():
    d = json.load(open(f"{rdir}/pilot_stage7_{key}_L{L}.json")); names = d["dir_names"]
    M = {n: np.array(feats(d["dirs"][n])) for n in names}; Lin = {n: np.array(feats(d["dirs"][n]["linear"])) for n in names}
    fam = {f: [n for n in names if n[:2] in (f + "A", f + "B")] for f in "est"}
    bank = fam["s"] + fam["t"]; blab = np.array([n[0] + n[3:] for n in bank])
    Yb = np.array([M[n] for n in bank]); Lb = np.array([Lin[n] for n in bank]); sd = Yb.std(0)
    def cal(tr, X):
        return np.column_stack([np.polyval(np.polyfit(Lb[tr, j], Yb[tr, j], 1), X[:, j]) for j in range(5)])
    P = np.empty_like(Yb)
    for u in np.unique(blab):
        te = blab == u; P[te] = cal(~te, Lb[te])
    E2 = (((Yb - P) / sd) ** 2).mean(1)  # per direction
    isS = np.array([n[0] == "s" for n in bank])
    # emotion error with full-bank calibration
    Ye = np.array([M[n] for n in fam["e"]]); Le = np.array([Lin[n] for n in fam["e"]])
    Ee = (((Ye - cal(np.ones(len(bank), bool), Le)) / sd) ** 2).mean(1)
    base = E2.mean()
    # null: ratio of a random 27-label subset of S (both halves) to the whole bank
    rng = np.random.default_rng(1); sl = np.unique(blab[isS]); rat = []
    for _ in range(5000):
        pick = set(rng.choice(sl, 27, replace=False)); m = np.array([b in pick for b in blab])
        rat.append(E2[m].mean() / E2[~m].mean())
    print(key, "E/S", round(Ee.mean() / E2[isS].mean(), 2), "T/S", round(E2[~isS].mean() / E2[isS].mean(), 2), "E/bank", round(Ee.mean() / base, 2),
          "S27-subset ratio 95/99pct", np.round(np.percentile(rat, [50, 95, 99]), 2))
