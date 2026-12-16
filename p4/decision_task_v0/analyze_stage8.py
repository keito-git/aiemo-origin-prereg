#!/usr/bin/env python3
"""
analyze_stage8.py - stage 8 (exploratory): how the steering effect per unit strength and the residual of the
first-order prediction change with strength s in {0.5, 1, 2} (s = 1 from stage 7).
theta(s) is per unit strength (a coded as +/- s). Under a smooth y, theta(s) = g.v + O(s^2), so the residual
theta(s) - theta_lin should scale roughly as s^2 if it is a higher-order effect (x1/4 at 0.5, x4 at 2).
Residuals are standardized per variable by the SD of theta(1) over the subreddit directions, on V, C, D, G.
Usage: python analyze_stage8.py results <model> <layer>  ->  results/pilot_stage8_<model>_L<layer>_analysis.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np


def main() -> None:
    rdir, key, L = Path(sys.argv[1]), sys.argv[2], int(sys.argv[3])
    s7 = json.loads((rdir / f"pilot_stage7_{key}_L{L}.json").read_text())
    s8 = json.loads((rdir / f"pilot_stage8_{key}_L{L}.json").read_text())
    names = list(s8["dirs"])
    th = {n: {"1.0": np.array(s7["dirs"][n]["th"]), **{s: np.array(s8["dirs"][n][s]["th"]) for s in ("0.5", "2.0")}}
          for n in names}
    lin = {n: np.array(s7["dirs"][n]["linear"]["th"]) for n in names}
    fam = {"emotion": [n for n in names if n[0] == "e"], "subreddit": [n for n in names if n[0] == "s"],
           "iso": [n for n in names if n.startswith("iso")]}
    sd = np.array([th[n]["1.0"] for n in fam["subreddit"]]).std(0)
    out = {}
    for f, ns in fam.items():
        m = {}
        for s in ("0.5", "1.0", "2.0"):
            T = np.array([th[n][s] for n in ns]); P = np.array([lin[n] for n in ns])
            R = (T - P) / sd
            m[s] = {"mean_sq_resid": round(float(np.mean(R ** 2)), 4),
                    "mean_sq_theta": round(float(np.mean((T / sd) ** 2)), 4),
                    "r_theta_lin": round(float(np.corrcoef(T.ravel(), P.ravel())[0, 1]), 3),
                    "slope_theta_on_lin": round(float(np.polyfit(P.ravel(), T.ravel(), 1)[0]), 3)}
        m["resid_ratio_0.5_to_1"] = round(m["0.5"]["mean_sq_resid"] / m["1.0"]["mean_sq_resid"], 3)
        m["resid_ratio_2_to_1"] = round(m["2.0"]["mean_sq_resid"] / m["1.0"]["mean_sq_resid"], 3)
        out[f] = m
    print(json.dumps(out, indent=1))
    (rdir / f"pilot_stage8_{key}_L{L}_analysis.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
