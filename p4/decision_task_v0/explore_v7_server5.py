#!/usr/bin/env python3
"""
explore_v7_server5.py - transfer to held-out emotions, texts and scenarios at once (NOT preregistered; review 4).
Residuals are computed separately on frames 0-7 and frames 8-15 (theta and the first-order prediction refitted on
those frames, bank calibration and bank SD on the same frames). The residual of a target emotion on text half B and
frame half 2 is predicted from the other emotions on text half A and frame half 1 (valence-group mean or
cosine-weighted mean), in all four orientations (text A/B x frame 1/2). Errors are relative to the shared
prediction (zero residual); the target's own residual from the other text and frame half is the reference.
Bootstrap over emotions for the recovered shares.
Usage: python explore_v7_server5.py <results_dir> <model_key> -> <results_dir>/explore_v7_server5_<model>.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from confirm_v7_analyze import GROUP, MODELS, calib, frame_stats, theta, wsd

RNG = np.random.default_rng(20261224)


def unit(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def main() -> None:
    rdir, key = Path(sys.argv[1]), sys.argv[2]
    stem = rdir / f"confirm_v7_{key}_L{MODELS[key]}"
    d = json.loads(stem.with_suffix(".json").read_text()); Y = dict(np.load(stem.with_suffix(".npz")))
    G = np.load(f"{stem}_grad.npy").astype(float); Vd = np.load(f"{stem}_dirs.npy").astype(float)
    names = d["dir_names"]; ix = {n: i for i, n in enumerate(names)}
    items = d["items"]; Dm = np.array([[it[k] for k in d["vars"]] for it in items], float)
    frames = np.array([it["frame"] for it in items]); fr = np.unique(frames); nF = len(fr)
    y0 = Y["y0"].astype(float)
    yp = np.array([Y[f"{n}|+1"] for n in names], float); ym = np.array([Y[f"{n}|-1"] for n in names], float)
    lin = (G @ Vd.T).T
    XtX, Xty = frame_stats(Dm, frames, y0, yp, ym)
    _, Xty_l = frame_stats(Dm, frames, y0, y0 + lin, y0 - lin)
    lab = d["labels"]; E = list(lab["e"])
    fam = {p: np.array([ix[f"{p}F:{x}"] for x in lab[p]]) for p in "est"}
    bank = np.concatenate([fam["s"], fam["t"]])
    grp = np.array([GROUP[e] for e in E]); n = len(E); idx = np.arange(n)
    cosE = unit(Vd[fam["e"]]) @ unit(Vd[fam["e"]]).T
    # residuals per text half (A/B) and frame half (0: frames 0-7, 1: frames 8-15)
    res = {}
    for fh in (0, 1):
        w = ((fr >= 8) == bool(fh)).astype(float)
        TH, TL = theta(XtX, Xty, w), theta(XtX, Xty_l, w)
        sd = wsd(TH[bank], np.ones(len(bank)))
        (a0, b0), _ = calib(TL[bank], TH[bank], np.ones(len(bank)))
        for h in "AB":
            ii = np.array([ix[f"e{h}:{x}"] for x in E])
            res[(h, fh)] = (TH[ii] - (a0 + b0 * TL[ii])) / sd

    def pred(src, i, how):
        o = idx != i
        if how == "group":
            return src[o & (grp == grp[i])].mean(0)
        ww = np.clip(cosE[i, o], 0, None); return (ww @ src[o]) / ww.sum()
    per = {k: np.zeros(n) for k in ("shared", "own", "group", "weighted_dir")}
    for (ht, ft), (hs, fs) in ((("B", 1), ("A", 0)), (("B", 0), ("A", 1)), (("A", 1), ("B", 0)), (("A", 0), ("B", 1))):
        tgt, src = res[(ht, ft)], res[(hs, fs)]
        per["shared"] += (tgt ** 2).mean(1) / 4
        per["own"] += ((tgt - src) ** 2).mean(1) / 4
        for how in ("group", "weighted_dir"):
            P = np.array([pred(src, i, how) for i in range(n)])
            per[how] += ((tgt - P) ** 2).mean(1) / 4
    sh = per["shared"].mean()
    out = {"model": key, "relative_error": {k: float(v.mean() / sh) for k, v in per.items()}}
    bs = {k: [] for k in ("group", "weighted_dir", "own")}
    for _ in range(10000):
        s = RNG.integers(0, n, n); den = per["shared"][s].mean()
        for k in bs:
            bs[k].append(1 - per[k][s].mean() / den)
    out["reduction_ci95"] = {k: [round(1 - float(per[k].mean() / sh), 4)] + np.percentile(v, [2.5, 97.5]).round(4).tolist()
                             for k, v in bs.items()}
    (rdir / f"explore_v7_server5_{key}.json").write_text(json.dumps(out, indent=1))
    print(key, json.dumps(out), flush=True)


if __name__ == "__main__":
    main()
