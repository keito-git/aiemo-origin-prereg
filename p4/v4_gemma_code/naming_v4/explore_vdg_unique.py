#!/usr/bin/env python3
"""
explore_vdg_unique.py - EXPLORATORY (not registered), CPU only, reads saved v3 outputs.

Question: within the "good/bad" family (V outcome level, D generic desirability,
G goal progress), which candidate carries variance of the axis signature that the
others do not? For each X in {V, D, G}:
  partial Spearman r(axis, X | other two)  (rank-transform, then partial Pearson)
on the raw (29-dim) and residual (27-dim) signatures, with a stratified scenario
bootstrap (B=2000) for 95% CIs. Also reports the same for all 9 candidates' unique
R^2 when regressing the axis on the three (rank) signatures.
Writes OUT_DIR/explore_vdg_unique.json (new file; nothing else is touched).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

sys.path.insert(0, "/root/aiemo/p4/naming_v4")
from model_config import MODEL, OUT_DIR                      # noqa: E402
from v3_common import weighted_means, scale_by_random, strata_of  # noqa: E402
import analyze_v3 as A                                        # noqa: E402

FAMILY = ["V", "D", "G"]
B = 2000
SEED = 20261209


def partial_r(e: np.ndarray, x: np.ndarray, z: np.ndarray) -> float:
    """Partial Pearson r(e, x | z) on ranks; z has shape (k, n)."""
    re, rx = rankdata(e), rankdata(x)
    Z = np.column_stack([np.ones(len(e))] + [rankdata(r) for r in z])
    res = lambda y: y - Z @ np.linalg.lstsq(Z, y, rcond=None)[0]
    a, b = res(re), res(rx)
    return float(a @ b / np.sqrt((a @ a) * (b @ b)))


def unique_r2(e: np.ndarray, rows: list[np.ndarray]) -> list[float]:
    """Drop in R^2 (ranks, OLS with intercept) when each row is removed."""
    y = rankdata(e)
    X = np.column_stack([np.ones(len(e))] + [rankdata(r) for r in rows])
    def r2(M):
        f = M @ np.linalg.lstsq(M, y, rcond=None)[0]
        return 1 - ((y - f) ** 2).sum() / ((y - y.mean()) ** 2).sum()
    full = r2(X)
    return [float(full - r2(np.delete(X, j + 1, axis=1))) for j in range(len(rows))] + [float(full)]


def stats(sig: np.ndarray, ai: int, fi: list[int]) -> dict:
    e = sig[ai]
    fam = [sig[j] for j in fi]
    out = {}
    for k, x in enumerate(FAMILY):
        others = [fam[m] for m in range(len(FAMILY)) if m != k]
        out[f"partial_{x}"] = partial_r(e, fam[k], others)
    u = unique_r2(e, fam)
    out.update({f"uniqueR2_{x}": u[k] for k, x in enumerate(FAMILY)})
    out["R2_full"] = u[-1]
    return out


def main() -> None:
    d = A.load_run()
    names = d["names"]
    raw, res, _, _ = A.dims_functions(d["rt"])
    ai = names.index("axis")
    fi = [names.index(x) for x in FAMILY]
    strata = strata_of(d["scen"])
    rm_full = weighted_means(d["rand"])

    def sigs(w):
        rm = weighted_means(d["rand"], w)
        s, _ = scale_by_random(weighted_means(d["named"], w), rm)
        return {"raw": raw(s), "residual": res(s)}

    obs = {t: stats(s, ai, fi) for t, s in sigs(None).items()}
    rng = np.random.default_rng(SEED)
    n = len(strata)
    boot = {t: {k: [] for k in obs[t]} for t in obs}
    for _ in range(B):
        w = np.zeros(n)
        for g in np.unique(strata):
            idx = np.flatnonzero(strata == g)
            np.add.at(w, rng.choice(idx, len(idx), replace=True), 1)
        for t, s in sigs(w).items():
            for k, v in stats(s, ai, fi).items():
                boot[t][k].append(v)
    out = {"model": MODEL, "exploratory": True, "B": B, "seed": SEED, "family": FAMILY}
    for t in obs:
        out[t] = {k: {"obs": round(obs[t][k], 4),
                      "ci95": [round(float(np.percentile(boot[t][k], 2.5)), 4),
                               round(float(np.percentile(boot[t][k], 97.5)), 4)]}
                  for k in obs[t]}
    (OUT_DIR / "explore_vdg_unique.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
