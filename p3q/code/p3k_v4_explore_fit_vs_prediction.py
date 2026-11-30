"""P3 main v4.1, post-hoc analysis requested by external review 9 (not preregistered; CPU only, existing data).

Question: is F's prospective prediction of the fresh causal effects explained by how well a subspace captures the
training-task gradients (x), rather than by F's particular axes?
For every 2D subspace U in the frozen sets (1000 random, 200 fit-matched) and every named candidate:
  x       = capture of the 37 v3.3 training gradients (same definition and data as p3k_v4_freeze.py)
  x_V/x_N = capture of the V / N training gradients only
  y       = prediction score on the 38 fresh tasks (main targets, mean over 3 anchor sets of Fisher z,
            V/N equally weighted), plus y_V and y_N
Fit y = b0 + b1 x over random + fit-matched subspaces; report F's residual and percentile among subspaces with similar x.

Usage: python p3k_v4_explore_fit_vs_prediction.py --grad_dir ../../results/p3_k_v33/Llama-3.1-8B-Instruct_L13
  --dirs ../../results/p3_k/dirs/directions_L13.npz --plan3 ../p3k_v3_task_plan.json
  --eligible3 ../../results/p3_k_v33/p3k_eligibility.json --frozen ../frozen_v4
  --pred ../../results/p3_v4/phaseA/predictions_v4.json --eff_dir ../../results/p3_v4/final/results/p3_v4/main --out out.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

import p3k_kill_tests as kt
from p3k_common import captured, orth_basis, top_k
from p3k_v4_predict import predict, zcorr


def training_gradients(a):
    """C_all (36 x n_train, A coordinates) exactly as in p3k_v4_freeze.py."""
    plan3 = json.load(open(a.plan3))
    el = set(json.load(open(a.eligible3))["eligible"])
    kt.TASKS = tuple(t for t in sorted(plan3, key=lambda t: (t[0] != "V", int(t[1:]))) if t in el)
    kt.ALL_MAPS = ("1", "2")
    T = kt.load_grad_dir(Path(a.grad_dir), ["1", "2"])["tasks"]
    valid = [t for t in kt.TASKS if t in T and all(T[t]["enter"][m] for m in ("1", "2"))]
    g = lambda t: np.mean([T[t]["g"][m] for m in ("1", "2")], 0)
    dirs = kt.load_dirs(a.dirs)
    aff = [i for i, x in enumerate(dirs["groups"]) if x in kt.DEFAULT_AFFECT.split(",")]
    Du = dirs["D"][aff] / np.linalg.norm(dirs["D"][aff], axis=1, keepdims=True)
    QA = orth_basis(Du.T)
    C = lambda ts: QA.T @ np.stack([g(t) for t in ts], 1)
    return valid, C(valid), C([t for t in valid if t[0] == "V"]), C([t for t in valid if t[0] == "N"]), QA.T @ Du.T


def main():
    ap = argparse.ArgumentParser()
    for k in ("grad_dir", "dirs", "plan3", "eligible3", "frozen", "pred", "eff_dir", "out"):
        ap.add_argument(f"--{k}", required=True)
    a = ap.parse_args()
    fr = dict(np.load(Path(a.frozen) / "frozen_v4.npz"))
    meta = json.load(open(Path(a.frozen) / "frozen_v4.json"))
    valid3, C_all, C_V, C_N, DA = training_gradients(a)
    # consistency with the frozen file
    assert np.allclose(DA, fr["DA"], atol=1e-5), "DA differs from frozen"
    assert abs(captured(fr["U_F"], C_all) - meta["train_capture"]["F"]) < 1e-6, "training capture of F differs"
    assert abs(captured(top_k(C_all, 2), C_all) - meta["train_capture"]["F"]) < 1e-6

    P = json.load(open(a.pred))
    tasks = P["valid"]
    Y = {}
    for t in tasks:
        y = np.full(36, np.nan)
        for m in "AB":
            j = json.load(open(Path(a.eff_dir) / f"eff_{t}_{m}.json"))
            y[j["dir_index"]] = j["y"]
        Y[t] = y
    sets = {t: [np.array(s, int) for s in meta["anchors"][t]["sets"]] for t in tasks}
    tm = {t: np.array(P["pred"][t]["targets_main"], int) for t in tasks}

    def score(U):
        z = {t: np.mean([zcorr(predict(DA, U, s, Y[t][s], tm[t]), Y[t][tm[t]]) for s in sets[t]]) for t in tasks}
        yV = float(np.mean([v for t, v in z.items() if t[0] == "V"]))
        yN = float(np.mean([v for t, v in z.items() if t[0] == "N"]))
        return (yV + yN) / 2, yV, yN

    rows = []
    for kind, Us in (("rand", fr["rand"]), ("fitm", fr["fitm"])):
        for i, U in enumerate(Us):
            rows.append((kind, i, captured(U, C_all), captured(U, C_V), captured(U, C_N)) + score(U))
    named = {nm[2:]: fr[nm] for nm in fr if nm.startswith("U_")}
    nrow = {nm: (captured(U, C_all), captured(U, C_V), captured(U, C_N)) + score(U) for nm, U in named.items()}
    # the frozen prediction of F must match the verdict (sanity)
    x = np.array([r[2] for r in rows]); y = np.array([r[5] for r in rows])
    xV, xN = np.array([r[3] for r in rows]), np.array([r[4] for r in rows])
    yV, yN = np.array([r[6] for r in rows]), np.array([r[7] for r in rows])

    def fit(xx, yy, x0, y0):
        b1, b0 = np.polyfit(xx, yy, 1)
        res = yy - (b0 + b1 * xx)
        return {"b0": float(b0), "b1": float(b1), "r": float(np.corrcoef(xx, yy)[0, 1]),
                "resid_sd": float(res.std(ddof=2)), "F_resid": float(y0 - (b0 + b1 * x0)),
                "F_resid_z": float((y0 - (b0 + b1 * x0)) / res.std(ddof=2)),
                "F_resid_percentile": float(np.mean(res < y0 - (b0 + b1 * x0)))}

    F = nrow["F"]
    out = {"note": "post-hoc, not preregistered (external review 9 #6)", "n_train": len(valid3),
           "n_fresh": len(tasks), "n_subspaces": len(rows),
           "overall": fit(x, y, F[0], F[3]),
           "V_by_Vcapture": fit(xV, yV, F[1], F[4]),
           "N_by_Ncapture": fit(xN, yN, F[2], F[5]),
           "V_by_allcapture": fit(x, yV, F[0], F[4]),
           "N_by_allcapture": fit(x, yN, F[0], F[5]),
           "rand_only": fit(x[:1000], y[:1000], F[0], F[3]),
           "named": {nm: dict(zip(("x", "x_V", "x_N", "y", "y_V", "y_N"), map(float, v))) for nm, v in nrow.items()},
           "rows": [dict(zip(("set", "i", "x", "x_V", "x_N", "y", "y_V", "y_N"), r)) for r in rows]}
    Path(a.out).write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps({k: v for k, v in out.items() if k not in ("rows", "named")}, indent=1))
    for nm in ("F", "F1", "F_disc", "F_Vtrain", "F_Ntrain", "H_VA_sun", "H_mag", "H_cat2", "H_ctrl"):
        print(nm, {k: round(v, 3) for k, v in out["named"][nm].items()})


if __name__ == "__main__":
    main()
