#!/usr/bin/env python3
"""
emotion_composition.py - EXPLORATORY (2026-12-13; external review 4, items 6 and 8.2). CPU only.
Gemma v4.
A. Composition: each of the 36 emotion-direction rating signatures (raw, 29 ratings) is fitted by
   ridge regression on the 9 candidate signatures (ranks, standardized; alpha by leave-one-rating-out
   CV over a fixed grid). The same fit is done for 1000 random-direction signatures as a reference.
   Reported: CV R^2 per emotion vs the random 95th percentile, and the standardized weights.
B. Axis stability: rebuild the group-A axis after leaving out each emotion-direction type
   (cat, app, va_ext, va_sun) and report |cos| with the original axis.
Writes OUT_DIR/emotion_composition.json only.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

sys.path.insert(0, "/root/aiemo/p4/naming_v4")
from model_config import OUT_DIR                      # noqa: E402
from v3_common import weighted_means, scale_by_random  # noqa: E402
import analyze_v3 as A                                 # noqa: E402

MAIN = Path("/root/aiemo/results/p4_main_gemma_v4")
CANDS = ["U", "S", "R", "V", "G", "A", "C", "Ag", "D"]
ALPHAS = [0.01, 0.1, 1.0, 10.0, 100.0]


def z(x):
    r = rankdata(x)
    return (r - r.mean()) / r.std()


def ridge(X, y, a):
    return np.linalg.solve(X.T @ X + a * np.eye(X.shape[1]), X.T @ y)


def cv_r2(X, y):
    best = (-np.inf, None)
    for a in ALPHAS:
        pred = np.empty_like(y)
        for i in range(len(y)):
            m = np.arange(len(y)) != i
            pred[i] = X[i] @ ridge(X[m], y[m], a)
        r2 = 1 - ((y - pred) ** 2).sum() / ((y - y.mean()) ** 2).sum()
        if r2 > best[0]:
            best = (r2, a)
    return best


def unit(v):
    return v / np.linalg.norm(v)


def main() -> None:
    d = A.load_run()
    names = d["names"]
    raw, _, _, _ = A.dims_functions(d["rt"])
    rm = weighted_means(d["rand"])
    s, _ = scale_by_random(weighted_means(d["named"]), rm)
    rs, _ = scale_by_random(rm, rm)
    sig, rsig = raw(s), raw(rs)
    X = np.column_stack([z(sig[names.index(c)]) for c in CANDS])
    out = {"exploratory": True, "candidates": CANDS, "emotions": {}}
    ref = np.array([cv_r2(X, z(rsig[k]))[0] for k in range(rsig.shape[0])])
    p95 = float(np.percentile(ref, 95))
    out["random_cv_r2"] = {"median": round(float(np.median(ref)), 3), "p95": round(p95, 3)}
    for n in names:
        if not n.startswith("emo:"):
            continue
        y = z(sig[names.index(n)])
        r2, a = cv_r2(X, y)
        w = ridge(X, y, a)
        out["emotions"][n[4:]] = {"cv_r2": round(float(r2), 3), "above_random_p95": bool(r2 > p95),
                                  "alpha": a, "weights": dict(zip(CANDS, np.round(w, 3).tolist()))}
    # B. axis stability (leave one direction type out)
    S = np.load(MAIN / "sig_emotion_a.npy").astype(np.float64)
    Dm = np.load(MAIN / "emotion_directions.npy").astype(np.float64)
    meta = json.loads((MAIN / "emotion_names.json").read_text())
    groups = np.array(meta["groups"])
    md = np.array(json.loads((MAIN / "massive_dims.json").read_text())["massive_dims"], dtype=int)
    orig = unit(np.load(MAIN / "axes_dev1.npz")["axis_0_direction"].astype(np.float64))

    def axis(rows):
        Ssub, Dsub = S[rows], Dm[rows]
        Z = (Ssub - Ssub.mean(0)) / Ssub.std(0, ddof=1)
        w, V = np.linalg.eigh(np.corrcoef(Z, rowvar=False))
        v = (Z @ V[:, -1]) @ Dsub
        v[md] = 0.0
        return unit(v), float(w[-1] / w.sum())

    out["axis_stability"] = {}
    for g in np.unique(groups):
        rows = np.flatnonzero(groups != g)
        v, share = axis(rows)
        out["axis_stability"][f"without_{g}"] = {"n_dirs": int(len(rows)), "abs_cos_with_original": round(abs(float(v @ orig)), 3),
                                                 "pc1_share": round(share, 3)}
    (OUT_DIR / "emotion_composition.json").write_text(json.dumps(out, indent=2))
    print("random", out["random_cv_r2"])
    for k, v in out["emotions"].items():
        top = sorted(v["weights"].items(), key=lambda t: -abs(t[1]))[:3]
        print(f"{k:22s} R2={v['cv_r2']:.2f} {'*' if v['above_random_p95'] else ' '} {top}")
    print(json.dumps(out["axis_stability"]))


if __name__ == "__main__":
    main()
