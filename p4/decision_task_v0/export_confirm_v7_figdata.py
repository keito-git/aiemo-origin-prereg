#!/usr/bin/env python3
"""
export_confirm_v7_figdata.py - per-direction values for the paper figures (full data, no bootstrap, no tests).
Reuses the fitting functions of the preregistered confirm_v7_analyze.py unchanged and repeats its full-data
calibration: bank = subreddit S + 20NG T full-set directions; bank labels predicted leave-one-label-out; emotions
predicted with the coefficients fitted on the whole bank; errors standardized by the bank SD.
Usage: python export_confirm_v7_figdata.py <results_dir> <model_key>
Writes <results_dir>/confirm_v7_figdata_<model>.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from confirm_v7_analyze import MODELS, calib, frame_stats, theta, wsd

V4 = ["V", "C", "D", "G"]


def main() -> None:
    rdir, key = Path(sys.argv[1]), sys.argv[2]
    stem = rdir / f"confirm_v7_{key}_L{MODELS[key]}"
    d = json.loads(stem.with_suffix(".json").read_text()); Y = dict(np.load(stem.with_suffix(".npz")))
    G = np.load(f"{stem}_grad.npy").astype(float); Vd = np.load(f"{stem}_dirs.npy").astype(float)
    names = d["dir_names"]; ix = {n: i for i, n in enumerate(names)}
    items = d["items"]; Dm = np.array([[it[k] for k in d["vars"]] for it in items], float)
    frames = np.array([it["frame"] for it in items]); nF = len(np.unique(frames))
    y0 = Y["y0"].astype(float)
    yp = np.array([Y[f"{n}|+1"] for n in names], float); ym = np.array([Y[f"{n}|-1"] for n in names], float)
    lin = (G @ Vd.T).T
    XtX, Xty = frame_stats(Dm, frames, y0, yp, ym)
    _, Xty_l = frame_stats(Dm, frames, y0, y0 + lin, y0 - lin)
    w = np.ones(nF)
    TH, TL = theta(XtX, Xty, w), theta(XtX, Xty_l, w)
    lab = d["labels"]
    fam = {p: np.array([ix[f"{p}F:{x}"] for x in lab[p]]) for p in "est"}
    bank = np.concatenate([fam["s"], fam["t"]])
    sd = wsd(TH[bank], np.ones(len(bank)))
    (a0, b0), (al, bl) = calib(TL[bank], TH[bank], np.ones(len(bank)))
    pred = {"e": a0 + b0 * TL[fam["e"]]}
    loo = al + bl * TL[bank]
    pred["s"], pred["t"] = loo[:len(fam["s"])], loo[len(fam["s"]):]
    out = {"model": key, "layer": MODELS[key], "sd_bank": sd.tolist(), "calib_full": [a0.tolist(), b0.tolist()],
           "vars": V4, "families": {}}
    for p, fname in (("e", "emotion"), ("s", "subreddit"), ("t", "20ng")):
        rows = []
        for k, lb in enumerate(lab[p]):
            i = fam[p][k]
            rows.append({"label": lb, "theta": TH[i].tolist(), "theta_lin": TL[i].tolist(),
                         "pred": pred[p][k].tolist(), "std_resid": ((TH[i] - pred[p][k]) / sd).tolist()})
        out["families"][fname] = rows
    # half-set residuals (A, B) with the full-bank coefficients for emotions and LOO coefficients for subreddits
    halves = {}
    for p in "es":
        for h in "AB":
            ii = np.array([ix[f"{p}{h}:{x}"] for x in lab[p]])
            if p == "e":
                r = (TH[ii] - (a0 + b0 * TL[ii])) / sd
            else:
                r = (TH[ii] - (al[:len(fam["s"])] + bl[:len(fam["s"])] * TL[ii])) / sd
            halves[f"{p}{h}"] = r.tolist()
    out["half_residuals"] = halves
    out["random"] = [{"name": n, "theta": TH[ix[n]].tolist(), "theta_lin": TL[ix[n]].tolist()}
                     for n in names if n.startswith("iso")]
    out["controls"] = {n: {"theta": TH[ix[n]].tolist(), "theta_lin": TL[ix[n]].tolist()}
                       for n in ("points", "ctl_quantity", "ctl_value") if n in ix}
    (rdir / f"confirm_v7_figdata_{key}.json").write_text(json.dumps(out, indent=1))
    print("wrote", rdir / f"confirm_v7_figdata_{key}.json")


if __name__ == "__main__":
    main()
