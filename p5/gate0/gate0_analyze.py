#!/usr/bin/env python3
"""
gate0_analyze.py - P5 gate 0 summary (exploratory, NOT preregistered).
G1  beta_V > 0 and beta_C < 0 without intervention
G2  the bonus-point control direction ("points") raises theta_V
G3  first-order prediction valid on non-emotion (bank) directions: median per-direction correlation of the
    per-item effect with the linear prediction >= 0.80, and leave-one-label-out calibrated prediction
    correlation >= 0.90 for every attribute
Also reports a preview of NMSE_E / NMSE_S (calibration on the bank, as in P4) and the split-half cosine of the
emotion directions.
Usage: python gate0_analyze.py <gate0_<key>.json> [<dirs_raw.npy>]
"""
from __future__ import annotations

import json
import sys

import numpy as np


def main() -> None:
    res = json.loads(open(sys.argv[1]).read())
    d = res["dirs"]
    beta = np.array(res["beta_noint"][1:])
    g1 = bool(beta[0] > 0 and beta[1] < 0)
    th_pts = d["points"]["th"]
    g2 = bool(th_pts[0] > 0)
    bank = [k for k in d if k.startswith(("sF:", "tF:"))]
    emo = [k for k in d if k.startswith("eF:")]
    med_r = float(np.median([d[k]["r_dy_linear"] for k in bank]))
    T = np.array([d[k]["th"] for k in bank]); Tl = np.array([d[k]["linear"]["th"] for k in bank])
    pred = np.empty_like(T)
    for i in range(len(bank)):
        m = np.arange(len(bank)) != i
        for j in range(4):
            b, a = np.polyfit(Tl[m, j], T[m, j], 1)
            pred[i, j] = a + b * Tl[i, j]
    r_ho = [float(np.corrcoef(pred[:, j], T[:, j])[0, 1]) for j in range(4)]
    g3 = bool(med_r >= 0.80 and min(r_ho) >= 0.90)
    s = T.std(0, ddof=1)
    coef = [np.polyfit(Tl[:, j], T[:, j], 1) for j in range(4)]
    E = np.array([d[k]["th"] for k in emo]); El = np.array([d[k]["linear"]["th"] for k in emo])
    Ep = np.column_stack([coef[j][1] + coef[j][0] * El[:, j] for j in range(4)])
    nmse_e = float(np.mean(((E - Ep) / s) ** 2)); nmse_s = float(np.mean(((T - pred) / s) ** 2))
    out = {"model": res["model"], "layer": res["layer"], "n_layers": res["n_layers"],
           "beta_noint": beta.round(4).tolist(), "G1": g1, "theta_points": th_pts, "G2": g2,
           "median_r_item_bank": round(med_r, 3), "r_heldout_by_attr": [round(x, 3) for x in r_ho], "G3": g3,
           "pass": g1 and g2 and g3, "preview_R": round(nmse_e / nmse_s, 3),
           "median_abs_theta_emotion_sd": round(float(np.median(np.abs(E) / s)), 3),
           "median_r_item_emotion": round(float(np.median([d[k]["r_dy_linear"] for k in emo])), 3)}
    if len(sys.argv) > 2:
        R = np.load(sys.argv[2]); names = res["dir_names"]
        labs = res["labels"]["e"]
        cos = []
        for e in labs:
            a, b = R[names.index(f"eA:{e}")], R[names.index(f"eB:{e}")]
            cos.append(float(a @ b / np.linalg.norm(a) / np.linalg.norm(b)))
        out["split_half_cos_emotion"] = {e: round(c, 3) for e, c in zip(labs, cos)}
        out["split_half_cos_median"] = round(float(np.median(cos)), 3)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
