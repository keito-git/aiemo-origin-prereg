#!/usr/bin/env python3
"""
explore_v4_extra.py - EXPLORATORY follow-up to the v4 Gemma result (2026-12-13), CPU only.
Reads the saved v4 outputs through the same loaders as explore_vdg_unique.py; writes a new file
OUT_DIR/explore_v4_extra.json and touches nothing else.

1. r(axis, V | other 8 candidates) on raw and residual signatures (registered as a descriptive
   item in prereg v4 §1), with the same stratified scenario bootstrap (B=2000, seed 20261209).
2. Spearman correlations among the 9 candidate signatures and the axis (raw, residual).
3. Sign-invariant quantity: product of the unique-V and unique-D (and unique-G) partial r's,
   which does not change when the axis is flipped.
"""
from __future__ import annotations

import json
import sys

import numpy as np
from scipy.stats import rankdata, spearmanr

sys.path.insert(0, "/root/aiemo/p4/naming_v4")
from model_config import MODEL, OUT_DIR                      # noqa: E402
from v3_common import weighted_means, scale_by_random, strata_of  # noqa: E402
import analyze_v3 as A                                        # noqa: E402
from explore_vdg_unique import partial_r                     # noqa: E402

B = 2000
SEED = 20261209


def main() -> None:
    d = A.load_run()
    names = d["names"]
    raw, res, _, _ = A.dims_functions(d["rt"])
    ai = names.index("axis")
    cands = [n for n in ["A", "Ag", "C", "G", "R", "S", "U", "V", "D"] if n in names]
    ci = {c: names.index(c) for c in cands}
    strata = strata_of(d["scen"])

    def sigs(w):
        rm = weighted_means(d["rand"], w)
        s, _ = scale_by_random(weighted_means(d["named"], w), rm)
        return {"raw": raw(s), "residual": res(s)}

    def stats(sig):
        e = sig[ai]
        others = [sig[ci[c]] for c in cands if c != "V"]
        out = {"partial_V_given_8": partial_r(e, sig[ci["V"]], others)}
        fam = {x: sig[ci[x]] for x in ("V", "D", "G")}
        pv = partial_r(e, fam["V"], [fam["D"], fam["G"]])
        pd = partial_r(e, fam["D"], [fam["V"], fam["G"]])
        pg = partial_r(e, fam["G"], [fam["V"], fam["D"]])
        out["sign_inv_VxD"] = pv * pd
        out["sign_inv_VxG"] = pv * pg
        out["abs_partial_V"] = abs(pv)
        return out

    obs_s = sigs(None)
    obs = {t: stats(s) for t, s in obs_s.items()}
    rng = np.random.default_rng(SEED)
    n = len(strata)
    boot = {t: {k: [] for k in obs[t]} for t in obs}
    for _ in range(B):
        w = np.zeros(n)
        for g in np.unique(strata):
            idx = np.flatnonzero(strata == g)
            np.add.at(w, rng.choice(idx, len(idx), replace=True), 1)
        for t, s in sigs(w).items():
            for k, v in stats(s).items():
                boot[t][k].append(v)
    out = {"model": MODEL, "exploratory": True, "B": B, "seed": SEED, "candidates": cands}
    for t in obs:
        out[t] = {k: {"obs": round(obs[t][k], 4),
                      "ci95": [round(float(np.percentile(boot[t][k], 2.5)), 4),
                               round(float(np.percentile(boot[t][k], 97.5)), 4)]}
                  for k in obs[t]}
        labs = ["axis"] + cands
        M = np.array([obs_s[t][ai]] + [obs_s[t][ci[c]] for c in cands])
        R = spearmanr(M.T).correlation
        out[t]["spearman_matrix"] = {"labels": labs, "r": np.round(R, 3).tolist()}
    (OUT_DIR / "explore_v4_extra.json").write_text(json.dumps(out, indent=2))
    print(json.dumps({t: {k: v for k, v in out[t].items() if k != "spearman_matrix"} for t in obs}, indent=1))


if __name__ == "__main__":
    main()
