"""Post-hoc (not preregistered): does the geometry of the 36 steering directions alone (no gradients) predict the
fresh effects? U_PCk = top-k left singular vectors of D_A (36 unit directions in A coordinates). Compared with F on
the same anchors/targets; also principal angles between F and the direction PCs, and between H_VA_sun and them."""
import json, sys
from pathlib import Path
import numpy as np
from p3k_common import captured, top_k
from p3k_v4_predict import predict, zcorr, boot_p
from p3k_v4_explore_fit_vs_prediction import training_gradients
import argparse

ap = argparse.ArgumentParser()
for k in ("grad_dir", "dirs", "plan3", "eligible3", "frozen", "pred", "eff_dir", "out"):
    ap.add_argument(f"--{k}", required=True)
a = ap.parse_args()
fr = dict(np.load(Path(a.frozen) / "frozen_v4.npz")); meta = json.load(open(Path(a.frozen) / "frozen_v4.json"))
_, C_all, C_V, C_N, DA = training_gradients(a)
P = json.load(open(a.pred)); tasks = P["valid"]
Y = {}
for t in tasks:
    y = np.full(36, np.nan)
    for m in "AB":
        j = json.load(open(Path(a.eff_dir) / f"eff_{t}_{m}.json")); y[j["dir_index"]] = j["y"]
    Y[t] = y
sets = {t: [np.array(s, int) for s in meta["anchors"][t]["sets"]] for t in tasks}
tm = {t: np.array(P["pred"][t]["targets_main"], int) for t in tasks}
z = lambda U: {t: float(np.mean([zcorr(predict(DA, U, s, Y[t][s], tm[t]), Y[t][tm[t]]) for s in sets[t]])) for t in tasks}
S = lambda d: (np.mean([v for t, v in d.items() if t[0] == "V"]) + np.mean([v for t, v in d.items() if t[0] == "N"])) / 2
ang = lambda U, W: np.degrees(np.arccos(np.clip(np.linalg.svd(U.T @ W, compute_uv=False), -1, 1))).round(1).tolist()
cands = {"F": fr["U_F"], "H_VA_sun": fr["U_H_VA_sun"], "H_cat2": fr["U_H_cat2"], "H_mag": fr["U_H_mag"]}
for k in (1, 2, 3):
    cands[f"dirPC{k}"] = top_k(DA, k)
zz = {nm: z(U) for nm, U in cands.items()}
rng = np.random.default_rng(20261130)
out = {"note": "post-hoc, not preregistered",
       "score": {nm: {"S": float(S(d)), "V": float(np.mean([v for t, v in d.items() if t[0] == "V"])),
                      "N": float(np.mean([v for t, v in d.items() if t[0] == "N"])), "train_capture": captured(cands[nm], C_all)}
                 for nm, d in zz.items()},
       "F_vs_dirPC2": boot_p({t: zz["F"][t] - zz["dirPC2"][t] for t in tasks}, rng),
       "angles_deg": {"F_vs_dirPC2": ang(cands["F"], cands["dirPC2"]), "H_VA_sun_vs_dirPC2": ang(cands["H_VA_sun"], cands["dirPC2"]),
                      "F_vs_H_VA_sun": ang(cands["F"], cands["H_VA_sun"]), "F1_vs_H_VA_sun": ang(fr["U_F1"], cands["H_VA_sun"]),
                      "F1_vs_dirPC1": ang(fr["U_F1"], cands["dirPC1"])}}
Path(a.out).write_text(json.dumps(out, indent=1, default=float))
print(json.dumps(out, indent=1, default=float))
