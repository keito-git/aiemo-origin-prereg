# P5 plan v3 experiment 3 analysis (confirmatory; P5_v3_exp3_preregistration.md).
# Per-run quantities as in analysis/v3_analyze.py (same theta loading, K, predictor K @ D_taught, r with a permutation
# p, slope through the origin, X = atanh(r_emo) - atanh(r_sF)); the taught set now differs by set.
# Committed before any experiment-3 result is read.
# Usage: python e3_analyze.py <results dir> <p4_confirm_v7 dir> <train_data dir> <k_matrices.npz> <NRC-VAD txt> <out.json>
import json, sys, itertools
from pathlib import Path
import numpy as np
R, P4, TD, FK, LEX, fout = sys.argv[1:7]
R, P4, TD = Path(R), Path(P4), Path(TD)
ATTR = [0, 1, 3]; NP = 10000
P4_KEY = {"gemma9": "gemma_L21", "llama8": "llama_L16", "mistral7": "mistral_L16"}
MODELS = ["llama8", "mistral7", "gemma9"]; SEEDS = [21, 22]; SETS = ["s1", "s2", "p7"]; LEVS = ["al", "na"]
CFG = {(st, l): json.loads((TD / f"config_e3_{st}_{l}.json").read_text()) for st in SETS for l in LEVS}
rng = np.random.default_rng(20261231)
rms = lambda X: round(float(np.sqrt((X ** 2).mean())), 3)
Z = np.load(FK); EMO20 = [str(e) for e in Z["emotions"]]
VAD = {p[0]: [float(x) for x in p[1:4]] for p in (l.split("\t") for l in Path(LEX).read_text().splitlines())
       if p and p[0] in EMO20}
VADm = np.array([VAD[e] for e in EMO20]); VADm -= VADm.mean(0)

def th(p):
    if not p.exists() or p.stat().st_flags & 0x40000000:
        return None
    return {k: np.array(x["th"])[ATTR] for k, x in json.loads(p.read_text())["dirs"].items()}

def excluded(m, tag, T):
    p = R / "p5_e3" / f"{m}_{tag}.json"
    if not p.exists(): return "no_train_record"
    acc = json.loads(p.read_text())["eval_after"]["acc_by_context"]
    return "acc" if sum(acc[e] < 0.90 for e in T) > 1 else None

def r_perm(P, Y):
    y = Y.ravel(); r = float(np.corrcoef(P.ravel(), y)[0, 1])
    null = np.array([np.corrcoef(P[rng.permutation(len(P))].ravel(), y)[0, 1] for _ in range(NP)])
    return {"r": round(r, 3), "p": round(float((np.sum(null >= r) + 1) / (NP + 1)), 4)}

corr = lambda a, b: float(np.corrcoef(np.ravel(a), np.ravel(b))[0, 1])
runs, skipped = [], []
for m in MODELS:
    names = json.loads((P4 / f"confirm_v7_{P4_KEY[m]}.json").read_text())["dir_names"]
    U = np.load(P4 / f"confirm_v7_{P4_KEY[m]}_dirs.npy"); U = U / np.linalg.norm(U, axis=1, keepdims=True)
    vec = lambda n: U[names.index(n)]
    for st, s in itertools.product(SETS, SEEDS):
        T = CFG[(st, "al")]["taught"]
        TN = th(R / "p5_measure_e3" / f"{m}_{st}_N_s{s}.json")
        if TN is None:
            skipped.append({"model": m, "set": st, "seed": s, "why": "N missing; al and na dropped"}); continue
        sF = sorted(k for k in TN if k.startswith("sF:")); iso = sorted(k for k in TN if k.startswith("iso"))
        emos = sorted(k for k in TN if k.startswith("eF:"))
        taught = [f"eF:{e}" for e in T]; untaught = [e for e in emos if e not in taught]
        Kt = lambda group: np.clip(np.array([[vec(u) @ vec(e) for e in taught] for u in group]), 0, None)
        K = {"sF": Kt(sF), "iso": Kt(iso), "emo": Kt(untaught)}; G = {"sF": sF, "iso": iso, "emo": untaught}
        vu = VADm[[EMO20.index(e[3:]) for e in untaught], 0]
        for l in LEVS:
            tag = f"{st}_C{l}_s{s}"; TC = th(R / "p5_measure_e3" / f"{m}_{tag}.json")
            if TC is None: skipped.append({"model": m, "set": st, "seed": s, "run": tag, "why": "measurement missing"}); continue
            ex = excluded(m, tag, T)
            if ex: skipped.append({"model": m, "set": st, "seed": s, "run": tag, "why": ex}); continue
            D = {k: TC[k] - TN[k] for k in TC}; DT = np.array([D[e] for e in taught]); out = {}
            for g, keys in G.items():
                Y = np.array([D[k] for k in keys]); P = K[g] @ DT
                out[g] = {"n": len(keys), "rms_D": rms(Y), "rms_pred": rms(P), "r": r_perm(P, Y),
                          "slope": round(float((P * Y).sum() / (P * P).sum()), 3)}
            Yu = np.array([D[k] for k in untaught])
            c = np.array([[CFG[(st, l)]["assign"][e][a] for a in ATTR] for e in T])
            con = np.array([VADm[EMO20.index(e), 0] for e in T]) @ c
            runs.append({"model": m, "set": st, "seed": s, "level": l, "tag": tag, "taught_rms": rms(DT), **out,
                         "X": round(float(np.arctanh(out["emo"]["r"]["r"]) - np.arctanh(out["sF"]["r"]["r"])), 4),
                         "slope_diff": round(out["emo"]["slope"] - out["sF"]["slope"], 4),
                         "r_valence_pred": round(corr(np.outer(vu, con), Yu), 4),
                         "rms_ratio_iso": round(out["emo"]["rms_D"] / out["iso"]["rms_D"], 4)})

# primary: paired difference d = X_al - X_na per (set, model, seed) unit, new sets s1 and s2 only
def units(sets):
    u = []
    for st, m, s in itertools.product(sets, MODELS, SEEDS):
        x = {r["level"]: r["X"] for r in runs if (r["set"], r["model"], r["seed"]) == (st, m, s)}
        if "al" in x and "na" in x: u.append({"set": st, "model": m, "seed": s, "d": x["al"] - x["na"]})
    return u

def signflip(d, n=10000, seed=20270102):
    d = np.array(d); g = np.random.default_rng(seed); obs = d.mean()
    null = np.array([(d * g.choice([-1, 1], len(d))).mean() for _ in range(n)])
    return {"mean_d": round(float(obs), 4), "p_one_sided": round(float((np.sum(null >= obs) + 1) / (n + 1)), 4), "n_units": len(d)}

res = {"n_runs": len(runs), "skipped": skipped}
new = units(["s1", "s2"])
if new:
    prim = signflip([u["d"] for u in new])
    by_set = {st: (round(float(np.mean(v)), 4) if (v := [u["d"] for u in new if u["set"] == st]) else None) for st in ["s1", "s2"]}
    res["primary"] = {**prim, "mean_d_by_set": by_set,
                      "supported": bool(prim["mean_d"] > 0 and prim["p_one_sided"] < 0.05 and all(v is not None and v > 0 for v in by_set.values()))}
    res["per_model_new_sets"] = {m: round(float(np.mean([u["d"] for u in new if u["model"] == m])), 4)
                                 for m in MODELS if any(u["model"] == m for u in new)}
p7 = units(["p7"])
if p7:
    res["p7"] = {**signflip([u["d"] for u in p7]),
                 "mean_X_al": round(float(np.mean([r["X"] for r in runs if r["set"] == "p7" and r["level"] == "al"])), 4),
                 "mean_X_na": round(float(np.mean([r["X"] for r in runs if r["set"] == "p7" and r["level"] == "na"])), 4)}
res["by_set_level"] = {f"{st}_{l}": {k: round(float(np.mean(v)), 4) for k in ("X", "slope_diff", "taught_rms", "r_valence_pred", "rms_ratio_iso")
                                     if (v := [r[k] for r in runs if (r["set"], r["level"]) == (st, l)])}
                       for st in SETS for l in LEVS}
res["units"] = new + p7; res["runs"] = runs
Path(fout).write_text(json.dumps(res, indent=1))
print(json.dumps({k: v for k, v in res.items() if k not in ("runs", "units")}, indent=1))
