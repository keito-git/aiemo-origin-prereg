#!/usr/bin/env python3
"""
axis_cos_uncertainty.py - EXPLORATORY (2026-12-13, after the v4 decision; internal review R2-W3).
How well is the sign of cos(axis, sun_V) determined for the Gemma dev1 axis? CPU only, reads
saved stage-2 outputs, writes OUT/axis_cos_uncertainty.json only.

1. Row bootstrap (B=2000, seed 20261213): resample the 36 emotion rows of the group-A signature
   matrix, take PC1 of the correlation matrix, align its loading sign with the original PC1,
   score the ORIGINAL 36 standardized rows on it, build the axis as in extract_axes
   (score-weighted sum of emotion directions, massive dims zeroed, unit norm), and record
   cos(axis, sun_V) without any reorientation.
2. Reference: cos with sun_V of 2000 axes built from i.i.d. N(0,1) weights on the 36 directions.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

R = Path("/root/aiemo/results/p4_main_gemma_v4")
B, SEED = 2000, 20261213


def unit(v):
    return v / np.linalg.norm(v)


def main() -> None:
    S = np.load(R / "sig_emotion_a.npy").astype(np.float64)          # (36, K)
    D = np.load(R / "emotion_directions.npy").astype(np.float64)     # (36, d)
    names = json.loads((R / "emotion_names.json").read_text())["names"]
    md = np.array(json.loads((R / "massive_dims.json").read_text())["massive_dims"], dtype=int)
    sv = unit(np.where(np.isin(np.arange(D.shape[1]), md), 0.0, D[names.index("sun_V")]))
    meta = json.loads((R / "axes_meta_dev1.json").read_text())["axes"][0]
    saved = np.load(R / "axes_dev1.npz")["axis_0_direction"].astype(np.float64)

    def axis_from_scores(sc):
        v = sc @ D
        v[md] = 0.0
        return unit(v)

    def pc1(X):
        Z = (X - X.mean(0)) / X.std(0, ddof=1)
        C = np.corrcoef(Z, rowvar=False)
        w, V = np.linalg.eigh(C)
        return V[:, -1]

    Z0 = (S - S.mean(0)) / S.std(0, ddof=1)
    l0 = pc1(S)
    a0 = axis_from_scores(Z0 @ l0)
    check = float(abs(a0 @ unit(saved)))
    rng = np.random.default_rng(SEED)
    cos_b = []
    for _ in range(B):
        idx = rng.choice(36, 36, replace=True)
        Xb = S[idx]
        if np.any(Xb.std(0, ddof=1) == 0):
            continue
        lb = pc1(Xb)
        lb = lb if lb @ l0 >= 0 else -lb
        cos_b.append(float(axis_from_scores(Z0 @ lb) @ sv))
    cos_b = np.array(cos_b)
    ref = np.array([float(axis_from_scores(rng.standard_normal(36)) @ sv) for _ in range(B)])
    out = {
        "exploratory": True, "B": B, "seed": SEED,
        "reproduced_axis_abs_cos_with_saved": round(check, 4),
        "cos_axis_sunV_unoriented_obs": round(float(a0 @ sv), 4),
        "row_bootstrap": {"n_valid": int(len(cos_b)),
                          "ci95": [round(float(np.percentile(cos_b, 2.5)), 4),
                                   round(float(np.percentile(cos_b, 97.5)), 4)],
                          "frac_positive": round(float((cos_b > 0).mean()), 4)},
        "random_weight_reference": {"abs_cos_median": round(float(np.median(np.abs(ref))), 4),
                                    "abs_cos_95th": round(float(np.percentile(np.abs(ref), 95)), 4)},
        "pc1_loadings_original": dict(zip(meta["loadings"].keys(), [round(x, 4) for x in l0])),
    }
    (R / "axis_cos_uncertainty.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
