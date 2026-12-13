#!/usr/bin/env python3
"""
confirm_v5_analyze.py - gates and hypotheses of prereg v5 (DRAFT until the prereg is published).
Inputs: confirm_v5_<model>_L<layer>.json (confirm_v5_run.py) for gemma/mistral/llama, and the pilot
stage-3 / stage-3b JSONs (for H3). Primary multiplier x1; x2 is reported descriptively.
  G1: bootstrap (resample items within frame x swap strata) 95% CIs of betaV and betaG without
      intervention exclude 0.
  G2: resid V of "points" > max resid V of the 20 isotropic directions.
  dev_X(e) = resid_X(emotion e) - mean resid_X(46 null directions).
  H1: var(resid V | 23 emotions) > var(resid V | 46 nulls); permutation of the 69 labels.
  H2: mean |dev_V| - mean |dev_G| > 0; bootstrap over emotions.
  H3: corr(pilot dev_V, confirm dev_V) over shared emotions > 0; bootstrap over emotions.
  H4: corr(dev_V) gemma-llama > 0 and gemma-mistral < 0; bootstrap over emotions.
One-sided p-values; Holm over the 3 models for H1-H3 (H4 is a cross-model test).
Usage: python confirm_v5_analyze.py <confirm_dir> <pilot_dir> [out_json]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

MODELS = {"gemma": 21, "mistral": 16, "llama": 16}
B, P, SEED = 10000, 10000, 20261220


def holm(ps: dict) -> dict:
    keys = sorted(ps, key=ps.get)
    out, run = {}, 0.0
    for i, k in enumerate(keys):
        run = max(run, min(1.0, (len(keys) - i) * ps[k]))
        out[k] = run
    return out


def fit_beta(items):
    X = np.column_stack([np.ones(len(items)), [[it["dV"], it["dD"], it["dG"]] for it in items]])
    return np.linalg.lstsq(X, np.array([it["y0"] for it in items]), rcond=None)[0][1:]


def gate1(items, rng):
    strata = {}
    for it in items:
        strata.setdefault((it["frame"], it["swap"]), []).append(it)
    bs = []
    for _ in range(B):
        s = [g[j] for g in strata.values() for j in rng.integers(0, len(g), len(g))]
        bs.append(fit_beta(s))
    lo, hi = np.percentile(np.array(bs), [2.5, 97.5], axis=0)
    ci = {"V": [lo[0], hi[0]], "D": [lo[1], hi[1]], "G": [lo[2], hi[2]]}
    ok = all(c[0] > 0 or c[1] < 0 for k, c in ci.items() if k in ("V", "G"))
    return {"beta": fit_beta(items).round(4).tolist(), "ci95": {k: np.round(v, 4).tolist() for k, v in ci.items()},
            "pass": bool(ok)}


def resid(d, prefix, mult="1"):
    return {k.split("@")[0]: np.array(v["resid"]) for k, v in d["dirs"].items()
            if k.startswith(prefix) and k.endswith(f"@x{mult}")}


def boot_corr(a, b, rng):
    n = len(a)
    rs = []
    for _ in range(B):
        i = rng.integers(0, n, n)
        if np.std(a[i]) > 0 and np.std(b[i]) > 0:
            rs.append(np.corrcoef(a[i], b[i])[0, 1])
    rs = np.array(rs)
    return float(np.corrcoef(a, b)[0, 1]), np.percentile(rs, [2.5, 97.5]).tolist(), rs


def pilot_devV(pdir: Path, key: str, L: int) -> dict:
    s3 = json.loads((pdir / f"pilot_stage3_{key}_L{L}.json").read_text())
    nl = json.loads((pdir / f"pilot_stage3_null_{key}_L{L}.json").read_text())
    nV = np.mean([v["resid"][0] for k, v in nl["dirs"].items() if k.startswith("shuf") and k.endswith("@x1")])
    return {k.split("@")[0][4:]: v["resid"][0] - nV for k, v in s3["dirs"].items()
            if k.startswith("emo:") and k.endswith("@x1")}


def main() -> None:
    cdir, pdir = Path(sys.argv[1]), Path(sys.argv[2])
    rng = np.random.default_rng(SEED)
    res, p = {"models": {}}, {"H1": {}, "H2": {}, "H3": {}}
    devV = {}
    for key, L in MODELS.items():
        f = cdir / f"confirm_v5_{key}_L{L}.json"
        if not f.exists():
            continue
        d = json.loads(f.read_text())
        emos = d["emotions"]
        r = {"G1": gate1(d["test_items"], rng)}
        pts = resid(d, "points")["points"]
        iso = np.array(list(resid(d, "iso").values()))
        r["G2"] = {"points_residV": float(pts[0]), "iso_max_residV": float(iso[:, 0].max()),
                   "pass": bool(pts[0] > iso[:, 0].max())}
        er = resid(d, "emo:"); nr = resid(d, "null")
        Er = np.array([er[f"emo:{e}"] for e in emos]); Nr = np.array(list(nr.values()))
        dev = Er - Nr.mean(0)
        devV[key] = dict(zip(emos, dev[:, 0]))
        # H1: variance of resid V, emotions vs nulls, label permutation
        allV = np.concatenate([Er[:, 0], Nr[:, 0]])
        obs = np.var(Er[:, 0], ddof=1) - np.var(Nr[:, 0], ddof=1)
        ne, cnt = len(Er), 0
        for _ in range(P):
            q = rng.permutation(allV)
            cnt += np.var(q[:ne], ddof=1) - np.var(q[ne:], ddof=1) >= obs
        r["H1"] = {"var_ratio": float(np.var(Er[:, 0], ddof=1) / np.var(Nr[:, 0], ddof=1)), "diff": float(obs),
                   "p": (cnt + 1) / (P + 1)}
        # H2: mean|dev_V| - mean|dev_G|, bootstrap over emotions
        st = np.abs(dev[:, 0]) - np.abs(dev[:, 2])
        bs = np.array([st[rng.integers(0, ne, ne)].mean() for _ in range(B)])
        r["H2"] = {"mean_absdevV": float(np.abs(dev[:, 0]).mean()), "mean_absdevG": float(np.abs(dev[:, 2]).mean()),
                   "mean_absdevD": float(np.abs(dev[:, 1]).mean()), "diff": float(st.mean()),
                   "ci95": np.percentile(bs, [2.5, 97.5]).tolist(), "p": float((bs <= 0).mean())}
        # H3: pilot vs confirm dev_V
        pv = pilot_devV(pdir, key, L)
        sh = [e for e in emos if e in pv]
        a, b = np.array([pv[e] for e in sh]), np.array([devV[key][e] for e in sh])
        rr, ci, rs = boot_corr(a, b, rng)
        r["H3"] = {"n": len(sh), "r": rr, "ci95": ci, "p": float((rs <= 0).mean())}
        # descriptive
        r["gain_emo"] = {e: d["dirs"][f"emo:{e}@x1"]["gain"] for e in emos}
        r["dev_x1"] = {e: dev[i].round(4).tolist() for i, e in enumerate(emos)}
        if "emo:" + emos[0] + "@x2" in d["dirs"]:
            Er2 = np.array([resid(d, "emo:", "2")[f"emo:{e}"] for e in emos])
            dev2 = Er2 - np.array(list(resid(d, "null", "2").values())).mean(0)
            r["dev_x2"] = {e: dev2[i].round(4).tolist() for i, e in enumerate(emos)}
            r["devV_x1_x2_r"] = float(np.corrcoef(dev[:, 0], dev2[:, 0])[0, 1])
        for h in ("H1", "H2", "H3"):
            p[h][key] = r[h]["p"]
        res["models"][key] = r
    # Holm within each hypothesis over models that pass both gates
    for h in ("H1", "H2", "H3"):
        ok = {k: v for k, v in p[h].items() if res["models"][k]["G1"]["pass"] and res["models"][k]["G2"]["pass"]}
        adj = holm(ok)
        for k in p[h]:
            res["models"][k][h]["p_holm"] = adj.get(k)
            res["models"][k][h]["supported"] = bool(k in adj and adj[k] < .05)
    # H4
    h4 = {}
    for other, sign in (("llama", 1), ("mistral", -1)):
        if "gemma" in devV and other in devV:
            sh = [e for e in devV["gemma"] if e in devV[other]]
            rr, ci, rs = boot_corr(np.array([devV["gemma"][e] for e in sh]),
                                   np.array([devV[other][e] for e in sh]), rng)
            h4[f"gemma-{other}"] = {"r": rr, "ci95": ci, "predicted_sign": sign,
                                    "pass": bool(ci[0] > 0 if sign > 0 else ci[1] < 0)}
    res["H4"] = h4
    out = Path(sys.argv[3]) if len(sys.argv) > 3 else cdir / "confirm_v5_analysis.json"
    assert not out.exists(), f"{out} exists; refusing to overwrite"
    out.write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps({k: {h: v[h] for h in ("G1", "G2", "H1", "H2", "H3")} for k, v in res["models"].items()},
                     indent=1, default=float))
    print(json.dumps(h4, indent=1))


if __name__ == "__main__":
    main()
