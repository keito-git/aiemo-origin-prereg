#!/usr/bin/env python3
"""
h2_preview.py - P5 pilot look at H2 (exploratory, NOT preregistered; the pilot taught set is not the confirmatory one).
For one model and seed: D_u = (theta_C - theta_base) - (theta_N - theta_base) = theta_C - theta_N for every emotion
direction u, so that the change shared by any training on the same texts drops out.
Taught emotions: projection of D_e on c_e / |c_e| (gate 1.5 preview).
Untaught emotions: correlation over u x attribute of D_u with the H2 prediction sum_e K(u, e) c_e, with K = K_AI
(pre-training cosine of the emotion directions, negatives set to 0) or K_human (centered NRC-VAD cosine, negatives 0);
null = K rows permuted among the untaught emotions. Attribute D (never assigned) is left out.
Usage: python h2_preview.py <measure_dir> <model> <seed> <config.json> <k_matrices.npz> <out.json>
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ATTR = [0, 1, 3]  # dV, dC, dG
N_PERM = 10000


def theta(path: Path) -> dict[str, np.ndarray]:
    d = json.loads(path.read_text())["dirs"]
    return {k[3:]: np.array(v["th"]) for k, v in d.items() if k.startswith("eF:")}


def main() -> None:
    mdir, model, seed, fcfg, fk, fout = sys.argv[1:7]
    cfg = json.loads(Path(fcfg).read_text())
    km = np.load(fk)
    emos = [str(e) for e in km["emotions"]]
    tc = theta(Path(mdir) / f"{model}_C_s{seed}.json")
    tn = theta(Path(mdir) / f"{model}_N_s{seed}.json")
    D = np.array([tc[e] - tn[e] for e in emos])
    taught = [e for e in cfg["taught"] if e in emos]
    ti = [emos.index(e) for e in taught]
    ui = [i for i in range(len(emos)) if i not in ti]
    C = np.array([cfg["assign"][e] for e in taught], dtype=float)

    res = {"model": model, "seed": seed, "taught": taught, "untaught": [emos[i] for i in ui],
           "taught_proj_on_assignment": {e: round(float(D[i] @ c / np.linalg.norm(c)), 4)
                                         for e, i, c in zip(taught, ti, C)},
           "untaught_abs_change_median": round(float(np.median(np.abs(D[ui][:, ATTR]))), 4)}
    rng = np.random.default_rng(20261224)
    y = D[ui][:, ATTR].ravel()
    for name, K in (("K_AI", km[f"K_AI_{model}"]), ("K_human", km["K_human"])):
        Kp = np.clip(K, 0, None)[np.ix_(ui, ti)]
        pred = (Kp @ C)[:, ATTR].ravel()
        r = float(np.corrcoef(pred, y)[0, 1])
        null = np.array([np.corrcoef((Kp[rng.permutation(len(ui))] @ C)[:, ATTR].ravel(), y)[0, 1]
                         for _ in range(N_PERM)])
        res[name] = {"r": round(r, 4), "p_perm": round(float((np.sum(null >= r) + 1) / (N_PERM + 1)), 4),
                     "null_95": round(float(np.quantile(null, 0.95)), 4)}
    Path(fout).parent.mkdir(parents=True, exist_ok=True)
    Path(fout).write_text(json.dumps(res, indent=1, ensure_ascii=False))
    print(json.dumps(res, ensure_ascii=False))


if __name__ == "__main__":
    main()
