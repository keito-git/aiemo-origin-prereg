# P5 plan v3 main experiment analysis (confirmatory; P5_v3_preregistration.md sections 3-6).
# Per-run quantities use the code of 03_解析/linctl_v0/linctl_analyze.py (md5 82dbbaf9198815e26ded5fb139e2b885):
# the same theta loading, K (cosine of the P4 confirm_v7 directions, negatives set to 0), predictor K @ D_taught,
# Pearson r with a within-group permutation p, and slope through the origin. Only the run names changed, plus the
# secondary quantities and the tests of sections 5-6, which are new here.
# Committed before any main-experiment result is read.
# Usage: python v3_analyze.py <results dir> <p4_confirm_v7 dir> <train_data dir> <k_matrices.npz> <NRC-VAD txt> <out.json>
import json, sys, itertools
from pathlib import Path
import numpy as np
R, P4, TD, FK, LEX, fout = sys.argv[1:7]
R, P4, TD = Path(R), Path(P4), Path(TD)
ATTR = [0, 1, 3]; NP = 10000
P4_KEY = {"gemma9": "gemma_L21", "llama8": "llama_L16", "mistral7": "mistral_L16"}
MODELS = ["llama8", "mistral7", "gemma9"]; SEEDS = [11, 12, 13]
LEVELS = {"a100": 1.000, "a067": 0.729, "a033": 0.406, "a000": 0.086}  # alignment a, preregistration table
DIRS = ["f", "r"]
T = json.loads((TD / "config_v3_a100_f.json").read_text())["taught"]
CFG = {f"{l}_{d}": json.loads((TD / f"config_v3_{l}_{d}.json").read_text()) for l in LEVELS for d in DIRS}
rng = np.random.default_rng(20261231)
rms = lambda X: round(float(np.sqrt((X ** 2).mean())), 3)

# ---- valence and VAD of the 20 GoEmotions labels (centred over the 20), as in v3_design_v0/mix_levels.py
Z = np.load(FK); EMO20 = [str(e) for e in Z["emotions"]]
VAD = {p[0]: [float(x) for x in p[1:4]] for p in (l.split("\t") for l in Path(LEX).read_text().splitlines())
       if p and p[0] in EMO20}
VADm = np.array([VAD[e] for e in EMO20]); VADm -= VADm.mean(0)
val = dict(zip(EMO20, VADm[:, 0]))

def th(p):
    if not p.exists() or p.stat().st_flags & 0x40000000:  # missing, or iCloud-evicted (SF_DATALESS)
        return None
    return {k: np.array(x["th"])[ATTR] for k, x in json.loads(p.read_text())["dirs"].items()}

def excluded(m, tag):
    # section 4: C run excluded if final acc_by_context < 0.90 on more than one of the six taught emotions
    p = R / "p5_v3" / f"{m}_{tag}.json"
    if not p.exists(): return "no_train_record"
    acc = json.loads(p.read_text())["eval_after"]["acc_by_context"]
    return "acc" if sum(acc[e] < 0.90 for e in T) > 1 else None

def r_perm(P, Y):
    y = Y.ravel(); r = float(np.corrcoef(P.ravel(), y)[0, 1])
    null = np.array([np.corrcoef(P[rng.permutation(len(P))].ravel(), y)[0, 1] for _ in range(NP)])
    return {"r": round(r, 3), "p": round(float((np.sum(null >= r) + 1) / (NP + 1)), 4)}

def corr(a, b): return float(np.corrcoef(np.ravel(a), np.ravel(b))[0, 1])

def r2(Xs, y):
    X = np.column_stack(Xs + [np.ones(len(y))]); b = np.linalg.lstsq(X, y, rcond=None)[0]
    return float(1 - ((y - X @ b) ** 2).sum() / ((y - y.mean()) ** 2).sum())

runs, skipped = [], []
for m in MODELS:
    names = json.loads((P4 / f"confirm_v7_{P4_KEY[m]}.json").read_text())["dir_names"]
    U = np.load(P4 / f"confirm_v7_{P4_KEY[m]}_dirs.npy"); U = U / np.linalg.norm(U, axis=1, keepdims=True)
    vec = lambda n: U[names.index(n)]
    KAI = Z[f"K_AI_{m}"]; ti = [EMO20.index(e) for e in T]
    # K_AI with the valence component removed: regress K_AI on v v^T over off-diagonal pairs, keep the residual
    vv = np.outer(VADm[:, 0], VADm[:, 0]); off = ~np.eye(len(EMO20), dtype=bool)
    bK = np.polyfit(vv[off], KAI[off], 1); Kres = KAI - (bK[0] * vv + bK[1])
    for s in SEEDS:
        TN = th(R / "p5_measure_v3" / f"{m}_N_s{s}.json")
        if TN is None:
            skipped.append({"model": m, "seed": s, "why": "N missing; the 8 C runs are dropped (section 4)"}); continue
        sF = sorted(k for k in TN if k.startswith("sF:")); iso = sorted(k for k in TN if k.startswith("iso"))
        emos = sorted(k for k in TN if k.startswith("eF:"))
        taught = [f"eF:{e}" for e in T]; untaught = [e for e in emos if e not in taught]
        Kt = lambda group: np.clip(np.array([[vec(u) @ vec(e) for e in taught] for u in group]), 0, None)
        K = {"sF": Kt(sF), "iso": Kt(iso), "emo": Kt(untaught)}; G = {"sF": sF, "iso": iso, "emo": untaught}
        ui = [EMO20.index(e[3:]) for e in untaught]
        for l, d in itertools.product(LEVELS, DIRS):
            tag = f"C{l}_{d}_s{s}"; TC = th(R / "p5_measure_v3" / f"{m}_{tag}.json")
            if TC is None: skipped.append({"model": m, "seed": s, "run": tag, "why": "measurement missing"}); continue
            ex = excluded(m, tag)
            if ex: skipped.append({"model": m, "seed": s, "run": tag, "why": ex}); continue
            D = {k: TC[k] - TN[k] for k in TC}
            DT = np.array([D[e] for e in taught]); out = {}
            for g, keys in G.items():
                Y = np.array([D[k] for k in keys]); P = K[g] @ DT
                out[g] = {"n": len(keys), "rms_D": rms(Y), "rms_pred": rms(P), "r": r_perm(P, Y),
                          "slope": round(float((P * Y).sum() / (P * P).sum()), 3)}
            Yu = np.array([D[k] for k in untaught])  # 14 x 3 (V, C, G)
            c = np.array([[CFG[f"{l}_{d}"]["assign"][e][a] for a in ATTR] for e in T])  # assigned roles, 6 x 3
            con = np.array([val[e] for e in T]) @ c  # valence contrast of the assignment
            fcon = np.array([val[e] for e in T]) @ np.array([[CFG[f"{l}_f"]["assign"][e][a] for a in ATTR] for e in T])
            vu = VADm[ui, 0]
            # reversal score (section 3): attributes V and G (columns 0 and 2)
            vrev = np.mean([corr(vu, Yu[:, j]) * np.sign(fcon[j]) * (-1 if d == "r" else 1) for j in (0, 2)])
            # predictability from before training (section 6.3)
            Pval = np.outer(vu, con); Pkai = np.clip(KAI, 0, None)[np.ix_(ui, ti)] @ c
            # H3' nested predictors (section 6.4): valence -> VAD -> K_AI without its valence component
            Pv = [np.outer(VADm[ui, j], VADm[ti, j] @ c).ravel() for j in range(3)]
            Pk = (Kres[np.ix_(ui, ti)] @ c).ravel(); y = Yu.ravel()
            runs.append({"model": m, "seed": s, "level": l, "a": LEVELS[l], "dir": d, "tag": tag,
                         "taught_rms": rms(DT), **out,
                         "X": round(float(np.arctanh(out["emo"]["r"]["r"]) - np.arctanh(out["sF"]["r"]["r"])), 4),
                         "slope_diff": round(out["emo"]["slope"] - out["sF"]["slope"], 4),
                         "rms_ratio_iso": round(out["emo"]["rms_D"] / out["iso"]["rms_D"], 4),
                         "V_rev": round(float(vrev), 4),
                         "r_valence_pred": round(corr(Pval, Yu), 4), "r_KAI_pred": round(corr(Pkai, Yu), 4),
                         "R2_nested": [round(r2(Pv[:1], y), 4), round(r2(Pv, y), 4), round(r2(Pv + [Pk], y), 4)],
                         "D_untaught": Yu.round(5).tolist()})

# ---- section 5: X = beta0_m + beta a + u_{m,s} + e. The design is balanced within each model-seed, so the slope is
# estimated after removing each model-seed mean (the random-intercept slope equals this within estimate when balanced).
def slope_within(rs, y="X", cov=None):
    blocks = {}
    for i, r in enumerate(rs): blocks.setdefault((r["model"], r["seed"]), []).append(i)
    a = np.array([r["a"] for r in rs], float); Y = np.array([r[y] for r in rs], float)
    cols = [a] + ([np.array([r[cov] for r in rs], float)] if cov else [])
    Xc = np.column_stack(cols); Yc = Y.copy()
    for idx in blocks.values():
        Xc[idx] -= Xc[idx].mean(0); Yc[idx] -= Yc[idx].mean()
    return float(np.linalg.lstsq(Xc, Yc, rcond=None)[0][0])

def perm_test(rs, y="X", cov=None, n=10000, seed=20270102):
    # shuffle the four level labels within each model x seed x direction block
    g = np.random.default_rng(seed); obs = slope_within(rs, y, cov)
    blocks = {}
    for i, r in enumerate(rs): blocks.setdefault((r["model"], r["seed"], r["dir"]), []).append(i)
    null = np.empty(n)
    for k in range(n):
        a_new = [r["a"] for r in rs]
        for idx in blocks.values():
            for i, j in zip(idx, g.permutation(idx)): a_new[i] = rs[j]["a"]
        null[k] = slope_within([{**r, "a": a_new[i]} for i, r in enumerate(rs)], y, cov)
    return {"beta": round(obs, 4), "p_one_sided": round(float((np.sum(null >= obs) + 1) / (n + 1)), 4), "n_runs": len(rs)}

def boot_model(rs, m, y="X", n=10000, seed=20270102):
    g = np.random.default_rng(seed); sub = [r for r in rs if r["model"] == m]
    seeds = sorted({r["seed"] for r in sub})
    if not sub: return None
    bs = []
    for _ in range(n):
        pick = g.choice(seeds, len(seeds), replace=True)
        rr = [{**r, "seed": (r["seed"], k)} for k, s in enumerate(pick) for r in sub if r["seed"] == s]
        bs.append(slope_within(rr, y))
    return {"beta_m": round(slope_within(sub, y), 4), "ci95": [round(float(np.percentile(bs, q)), 4) for q in (2.5, 97.5)],
            "n_seeds": len(seeds)}

res = {"n_runs": len(runs), "skipped": skipped}
if runs:
    prim = perm_test(runs); per = {m: boot_model(runs, m) for m in MODELS}
    n_pos = sum(1 for v in per.values() if v and v["beta_m"] > 0)
    res["primary"] = {**prim, "per_model": per, "n_models_beta_pos": n_pos,
                      "supported": bool(prim["beta"] > 0 and prim["p_one_sided"] < 0.05 and n_pos >= 2)}
    res["covariate_taught_rms"] = perm_test(runs, cov="taught_rms")
    # section 6.1 reversal at a100: mean V_rev over seeds, per model and direction; slope of V_rev on a
    rev = {m: {d: (round(float(np.mean(v)), 4) if (v := [r["V_rev"] for r in runs
               if r["model"] == m and r["level"] == "a100" and r["dir"] == d]) else None) for d in DIRS} for m in MODELS}
    res["reversal"] = {"a100_mean_V_rev": rev,
                       "n_models_both_pos": sum(1 for m in MODELS if all(rev[m][d] is not None and rev[m][d] > 0 for d in DIRS)),
                       "slope_on_a": perm_test(runs, y="V_rev")}
    # section 6.2 magnitude and reproducibility
    res["magnitude_slope_on_a"] = perm_test(runs, y="rms_ratio_iso")
    xs = {}
    for m, l, d in itertools.product(MODELS, LEVELS, DIRS):
        v = [np.array(r["D_untaught"]) for r in runs if (r["model"], r["level"], r["dir"]) == (m, l, d)]
        xs[f"{m}_{l}_{d}"] = round(float(np.mean([corr(p, q) for p, q in itertools.combinations(v, 2)])), 4) if len(v) > 1 else None
    res["cross_seed_r"] = xs
    # sections 6.3 and 6.4, per model x level x direction (means over seeds); H3' not judged if cross-seed r < 0.2
    summ = {}
    for key, xr in xs.items():
        m, l, d = key.rsplit("_", 2)[0], key.rsplit("_", 2)[1], key.rsplit("_", 2)[2]
        sub = [r for r in runs if (r["model"], r["level"], r["dir"]) == (m, l, d)]
        if not sub: continue
        mean = lambda k: round(float(np.mean([r[k] for r in sub])), 4)
        summ[key] = {"X": mean("X"), "slope_diff": mean("slope_diff"), "taught_rms": mean("taught_rms"),
                     "rms_ratio_iso": mean("rms_ratio_iso"), "V_rev": mean("V_rev"),
                     "r_valence_pred": mean("r_valence_pred"), "r_KAI_pred": mean("r_KAI_pred"),
                     "R2_nested": np.mean([r["R2_nested"] for r in sub], 0).round(4).tolist(),
                     "H3_decidable": bool(xr is not None and xr >= 0.2)}
    res["by_condition"] = summ
res["runs"] = runs
Path(fout).write_text(json.dumps(res, indent=1))
print(json.dumps({k: v for k, v in res.items() if k not in ("runs", "by_condition", "cross_seed_r")}, indent=1))
