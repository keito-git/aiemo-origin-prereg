"""Exploratory k-sweep (review R3, 2026-12-02; not preregistered). CPU only, published effects only.
For k = 1..4: gradient-derived subspace top_k(C_all) and direction-geometry subspace top_k(D_A); prediction score
overall (V/N equal weight) and by kind, with the same anchors, targets and score as p3q_principle.py.
k = 4 with four anchors is exactly determined; the median anchor condition number is reported for every k.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from p3k_common import top_k
from p3k_v4_explore_fit_vs_prediction import training_gradients
from p3k_v4_predict import predict, zcorr


def main():
    ap = argparse.ArgumentParser()
    for k in ("grad_dir", "dirs", "plan3", "eligible3", "frozen", "pred", "eff_dir", "out"):
        ap.add_argument(f"--{k}", required=True)
    a = ap.parse_args()
    fr = dict(np.load(Path(a.frozen) / "frozen_v4.npz"))
    meta = json.load(open(Path(a.frozen) / "frozen_v4.json"))
    P = json.load(open(a.pred))
    _, C, _, _, DA = training_gradients(a)
    assert np.allclose(DA, fr["DA"], atol=1e-5)
    nd = DA.shape[1]
    tasks = P["valid"]
    Y = {}
    for t in tasks:
        y = np.full(nd, np.nan)
        for m in "AB":
            j = json.load(open(Path(a.eff_dir) / f"eff_{t}_{m}.json"))
            y[j["dir_index"]] = j["y"]
        Y[t] = y
    sets = {t: [np.array(s, int) for s in meta["anchors"][t]["sets"]] for t in tasks}
    tm = {t: np.array(P["pred"][t]["targets_main"], int) for t in tasks}
    isV = np.array([t[0] == "V" for t in tasks])
    out = {}
    for k in (1, 2, 3, 4):
        for nm, U in (("grad", top_k(C, k)), ("dir", top_k(DA, k))):
            z = np.array([np.mean([zcorr(predict(DA, U, s, Y[t][s], tm[t]), Y[t][tm[t]]) for s in sets[t]]) for t in tasks])
            cond = float(np.median([np.linalg.cond(DA[:, s].T @ U) for t in tasks for s in sets[t]]))
            out[f"{nm}_k{k}"] = {"S": float((z[isV].mean() + z[~isV].mean()) / 2), "V": float(z[isV].mean()),
                                 "N": float(z[~isV].mean()), "cond_median": cond}
    Path(a.out).write_text(json.dumps(out, indent=1))
    for kk, v in out.items():
        print(kk, {x: round(y, 3) for x, y in v.items()})


if __name__ == "__main__":
    main()
