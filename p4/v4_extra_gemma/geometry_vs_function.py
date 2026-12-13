#!/usr/bin/env python3
"""
geometry_vs_function.py - EXPLORATORY (2026-12-13; external review 4, item 8.1). CPU only.
Gemma v4: compare the similarity of the 9 candidate directions in activation space (cosine,
massive dims zeroed) with the similarity of their rating signatures (Spearman, raw and residual).
Also reports how similar the signatures of RANDOM directions are to each other, as a reference
for a shared response mode. Writes OUT_DIR/geometry_vs_function.json only.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

sys.path.insert(0, "/root/aiemo/p4/naming_v4")
from model_config import OUT_DIR                      # noqa: E402
from v3_common import weighted_means, scale_by_random  # noqa: E402
import analyze_v3 as A                                 # noqa: E402

MAIN = Path("/root/aiemo/results/p4_main_gemma_v4")
CANDS = ["U", "S", "R", "V", "G", "A", "C", "Ag", "D"]


def unit(v):
    return v / np.linalg.norm(v)


def offdiag(M):
    i, j = np.triu_indices(M.shape[0], 1)
    return M[i, j]


def main() -> None:
    md = np.array(json.loads((MAIN / "massive_dims.json").read_text())["massive_dims"], dtype=int)
    z = np.load(MAIN / "candidate_directions.npz")
    dz = np.load(OUT_DIR / "d_direction.npz")
    dkey = [k for k in dz.files if dz[k].ndim == 1 and dz[k].shape[0] == z["V"].shape[0]][0]
    dirs = {c: z[c].astype(np.float64) for c in CANDS if c != "D"}
    dirs["D"] = dz[dkey].astype(np.float64)
    for c in dirs:
        v = dirs[c].copy(); v[md] = 0.0; dirs[c] = unit(v)
    Cos = np.array([[dirs[a] @ dirs[b] for b in CANDS] for a in CANDS])

    d = A.load_run()
    names = d["names"]
    raw, res, _, _ = A.dims_functions(d["rt"])
    rm = weighted_means(d["rand"])
    s, _ = scale_by_random(weighted_means(d["named"]), rm)
    rs, _ = scale_by_random(rm, rm)
    out = {"exploratory": True, "candidates": CANDS, "d_key": dkey,
           "cos_matrix": np.round(Cos, 3).tolist()}
    rng = np.random.default_rng(20261213)
    for t, f in (("raw", raw), ("residual", res)):
        sig = f(s)
        Sg = np.array([sig[names.index(c)] for c in CANDS])
        R = spearmanr(Sg.T).correlation
        rsig = f(rs)
        pick = rng.choice(rsig.shape[0], 200, replace=False)
        Rr = spearmanr(rsig[pick].T).correlation
        rr = np.abs(offdiag(Rr))
        out[t] = {"signature_spearman": np.round(R, 3).tolist(),
                  "corr_cos_vs_signature_offdiag": round(float(np.corrcoef(offdiag(Cos), offdiag(R))[0, 1]), 3),
                  "mean_abs_signature_r_candidates": round(float(np.abs(offdiag(R)).mean()), 3),
                  "random_pairs_abs_r": {"median": round(float(np.median(rr)), 3),
                                         "p95": round(float(np.percentile(rr, 95)), 3)}}
    out["mean_abs_cos_candidates"] = round(float(np.abs(offdiag(Cos)).mean()), 3)
    (OUT_DIR / "geometry_vs_function.json").write_text(json.dumps(out, indent=2))
    print(json.dumps({k: v for k, v in out.items() if k not in ("raw", "residual")}, indent=0)[:1500])
    for t in ("raw", "residual"):
        print(t, {k: v for k, v in out[t].items() if k != "signature_spearman"})


if __name__ == "__main__":
    main()
