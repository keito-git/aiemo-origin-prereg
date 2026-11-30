"""P3 main experiment v4.1 (CPU): phase-A predictions and the final verdict.
Design: 00_研究計画/29_本実験設計_錨予測_v4.1_20261130.md §2-§6.

--phase A      after the no-steering validity and the phase-A steering (anchors only):
               coverage gate -> numerical predictions of every candidate for every valid task -> predictions_v4.json
               (+ predictions_v4_null.npz for the random / fit-matched subspaces, its hash inside the json) and
               predictions_v4.sha256. Phase B (p3k_v4_steer.py --mode B) refuses to run without this hash.
--phase final  after phase B: correlations between the frozen predictions and the measured target effects, tests.
--selftest     synthetic data through the same code (T2-truth: F should win; T1-truth: it should not).

Prediction (anchors a, candidate basis U in A coordinates, D_A = A-coordinates of the 36 unit directions):
  c = argmin |y_a - D_A[:, a]^T U c|,  y_hat_i = D_A[:, i]^T U c   for every target i.
Targets: main test = the 36 directions minus the union of the task's anchors; direction-set holdout = the other half
(A2 for side-A1 tasks and vice versa), predicted with F_{A_side} (H candidates unchanged).
Per task: z_t(U) = mean over the 3 anchor sets of atanh(corr(y_hat, y) on the targets).
Statistic of a contrast: S = (mean_V dz + mean_N dz) / 2. One-sided bootstrap over tasks stratified by V/N.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

COVERAGE = {"n_min": 20, "per_kind_min": 10, "per_domain_min": 2}
HUMAN = ("H_VA_sun", "H_VA_ext_emobank", "H_VA_ext_nrc", "H_VA_sun_matched", "H_cat2", "H_cat3", "H_app")
NAMED = ("F", "F1", "F_disc", "F_Vtrain", "F_Ntrain", "F_A1", "F_A2") + HUMAN + ("H_mag", "H_ctrl")
B_BOOT, SEED_BOOT, ALPHA = 10000, 20261217, 0.05


def predict(DA, U, a_idx, y_a, t_idx):
    c = np.linalg.lstsq(DA[:, a_idx].T @ U, y_a, rcond=None)[0]
    return DA[:, t_idx].T @ U @ c


def zcorr(p, y):
    r = np.corrcoef(p, y)[0, 1]
    return float(np.arctanh(np.clip(r, -0.999, 0.999)))


def boot_p(dz: dict, rng, two_sided=False) -> dict:
    """dz: task -> value. S = (mean_V + mean_N) / 2; bootstrap stratified by V/N; one-sided p = P(S* <= 0)."""
    V = np.array([v for t, v in dz.items() if t[0] == "V"])
    N = np.array([v for t, v in dz.items() if t[0] == "N"])
    S = float((V.mean() + N.mean()) / 2)
    bV = V[rng.integers(0, len(V), (B_BOOT, len(V)))].mean(1)
    bN = N[rng.integers(0, len(N), (B_BOOT, len(N)))].mean(1)
    bs = (bV + bN) / 2
    p1 = float(np.mean(bs <= 0))
    out = {"S": S, "mean_V": float(V.mean()), "mean_N": float(N.mean()), "n_V": len(V), "n_N": len(N),
           "ci95": [float(np.quantile(bs, .025)), float(np.quantile(bs, .975))], "p_one_sided": p1}
    if two_sided:
        out["p_two_sided"] = float(min(1.0, 2 * min(p1, np.mean(bs >= 0))))
    return out


def coverage(valid, plan):
    dom = sorted({v["domain"] for v in plan.values()})
    per = {d: sum(plan[t]["domain"] == d for t in valid) for d in dom}
    cells = {f"{d}{k}": sum(plan[t]["domain"] == d and t[0] == k for t in valid) for d in dom for k in "VN"}
    nV, nN = sum(t[0] == "V" for t in valid), sum(t[0] == "N" for t in valid)
    ok = len(valid) >= COVERAGE["n_min"] and min(nV, nN) >= COVERAGE["per_kind_min"] and \
        min(per.values()) >= COVERAGE["per_domain_min"]
    return {"rule": COVERAGE, "n_valid": len(valid), "n_V": nV, "n_N": nN, "per_domain": per,
            "domain_x_kind": cells, "ok": bool(ok)}


def phase_A(fr, meta, effA: dict, valid: list[str]) -> tuple[dict, dict]:
    """Numerical predictions from the anchors only. effA[t]: {dir_index: y}."""
    DA = fr["DA"]
    n = DA.shape[1]
    A_half = {1: list(fr["A1"]), 2: list(fr["A2"])}
    pred, null = {}, {"rand": [], "fitm": []}
    for t in valid:
        an = meta["anchors"][t]
        side, sets = an["side"], [np.array(s) for s in an["sets"]]
        union = sorted({i for s in sets for i in s})
        tmain = [i for i in range(n) if i not in union]
        thold = A_half[3 - side]
        y = effA[t]
        rec = {"side": side, "targets_main": tmain, "targets_hold": thold, "main": {}, "hold": {}}
        for nm in NAMED:
            U = fr[f"U_{nm}"]
            rec["main"][nm] = [predict(DA, U, s, np.array([y[i] for i in s]), tmain).tolist() for s in sets]
        for nm in ("F_A1" if side == 1 else "F_A2",) + HUMAN + ("H_mag", "H_ctrl"):
            U = fr[f"U_{nm}"]
            rec["hold"][nm] = [predict(DA, U, s, np.array([y[i] for i in s]), thold).tolist() for s in sets]
        for key in ("rand", "fitm"):
            null[key].append(np.stack([np.stack([predict(DA, U, s, np.array([y[i] for i in s]), tmain)
                                                 for s in sets]) for U in fr[key]]))   # n_U x 3 x n_targets
        pred[t] = rec
    return pred, null


def final(fr, pred, null, valid, y_full: dict, effAB_halves: dict, rng) -> dict:
    """Tests of design §4 from the frozen predictions and the measured effects y_full[t] (36 values)."""
    z = {}
    for t in valid:
        y = np.asarray(y_full[t])
        r = pred[t]
        # indices come back from predictions_v4.json; A1/A2 were numpy ints and were serialised as floats
        tm, th = [int(i) for i in r["targets_main"]], [int(i) for i in r["targets_hold"]]
        z[t] = {"main": {nm: float(np.mean([zcorr(np.array(p), y[tm]) for p in r["main"][nm]])) for nm in r["main"]},
                "hold": {nm: float(np.mean([zcorr(np.array(p), y[th]) for p in r["hold"][nm]])) for nm in r["hold"]}}
    dz = lambda a, b, part="main": {t: z[t][part][a] - z[t][part][b] for t in valid}
    out = {"z": z}
    # primary: three conditions (intersection-union)
    c1 = boot_p(dz("F", "H_VA_sun"), rng)
    c2 = boot_p(dz("F", "H_mag"), rng)
    zr = lambda t, j, key: float(np.mean([zcorr(null[key][valid.index(t)][j, k], np.asarray(y_full[t])
                                                [[int(i) for i in pred[t]["targets_main"]]]) for k in range(3)]))
    stat = lambda vals: float((np.mean([v for t, v in vals.items() if t[0] == "V"]) +
                               np.mean([v for t, v in vals.items() if t[0] == "N"])) / 2)
    sF = stat({t: z[t]["main"]["F"] for t in valid})
    s_rand = np.array([stat({t: zr(t, j, "rand") for t in valid}) for j in range(len(fr["rand"]))])
    c3 = {"S_F": sF, "null_mean": float(s_rand.mean()), "null_q95": float(np.quantile(s_rand, .95)),
          "p_emp": float((1 + np.sum(s_rand >= sF)) / (1 + len(s_rand)))}
    passed = c1["p_one_sided"] < ALPHA and c2["p_one_sided"] < ALPHA and c3["p_emp"] < ALPHA
    out["primary"] = {"F_vs_H_VA_sun": c1, "F_vs_H_mag": c2, "F_vs_random": c3, "pass": bool(passed)}
    # direction-set holdout
    dh = {t: z[t]["hold"]["F_A1" if pred[t]["side"] == 1 else "F_A2"] - z[t]["hold"]["H_VA_sun"] for t in valid}
    hb = boot_p(dh, rng)
    out["holdout"] = {"F_side_vs_H_VA_sun": hb, "pass": bool(hb["p_one_sided"] < ALPHA),
                      "by_side": {s: boot_p({t: v for t, v in dh.items() if pred[t]["side"] == s}, rng)
                                  for s in (1, 2) if len({t[0] for t in dh if pred[t]["side"] == s}) == 2}}
    # secondary
    sec = {f"F_vs_{h}": boot_p(dz("F", h), rng) for h in HUMAN[1:] + ("H_ctrl",)}
    env = {t: z[t]["main"]["F"] - max(z[t]["main"][h] for h in HUMAN) for t in valid}
    sec["F_vs_human_envelope"] = boot_p(env, rng)
    sec["F_disc_vs_H_VA_sun"] = boot_p(dz("F_disc", "H_VA_sun"), rng)
    sec["Delta_dim_F_vs_F1"] = boot_p(dz("F", "F1"), rng, two_sided=True)
    s_fitm = np.array([stat({t: zr(t, j, "fitm") for t in valid}) for j in range(len(fr["fitm"]))])
    sec["F_vs_fit_matched"] = {"S_F": sF, "fitm_mean": float(s_fitm.mean()),
                               "percentile_of_F": float(np.mean(s_fitm < sF))}
    sec["by_kind"] = {k: {nm: float(np.mean([z[t]["main"][nm] for t in valid if t[0] == k])) for nm in
                          ("F", "F1", "H_VA_sun", "H_mag", "F_Vtrain", "F_Ntrain")} for k in "VN"}
    sec["Delta_dim_by_kind"] = {k: float(np.mean([z[t]["main"]["F"] - z[t]["main"]["F1"] for t in valid
                                                  if t[0] == k])) for k in "VN"}
    sec["Hcore_cross_kind"] = {"F_Vtrain_on_N": float(np.mean([z[t]["main"]["F_Vtrain"] for t in valid if t[0] == "N"])),
                               "F_Ntrain_on_V": float(np.mean([z[t]["main"]["F_Ntrain"] for t in valid if t[0] == "V"]))}
    # tau check (even / odd scenario halves of the 36 effects)
    tau = {}
    for t, (ye, yo) in effAB_halves.items():
        ye, yo, yf = np.asarray(ye), np.asarray(yo), np.asarray(y_full[t])
        nv = np.var(ye - yo, ddof=1) / 4
        tau[t] = float(np.sqrt(nv / max(np.var(yf, ddof=1) - nv, 1e-12)))
    sec["tau"] = {"per_task": tau, "median": float(np.median(list(tau.values())))}
    out["secondary"] = sec
    return out


def verdict_text(res) -> str:
    p, h = res["primary"]["pass"], res["holdout"]["pass"]
    if p and h:
        return "PASS_TASK_AND_DIRECTION_HOLDOUT"
    if p:
        return "PASS_TASK_HOLDOUT"
    fails = [k for k, ok in (("H_VA_sun", res["primary"]["F_vs_H_VA_sun"]["p_one_sided"] < ALPHA),
                             ("H_mag", res["primary"]["F_vs_H_mag"]["p_one_sided"] < ALPHA),
                             ("random", res["primary"]["F_vs_random"]["p_emp"] < ALPHA)) if not ok]
    return "FAIL_" + "_".join(fails)


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def selftest() -> int:
    """Synthetic T2 / T1 truths through phase_A and final with the real frozen geometry shape (random here)."""
    rng = np.random.default_rng(0)
    ok = True
    for truth in ("T2", "T1"):
        a = 36
        DA = np.linalg.qr(rng.standard_normal((a, a)))[0] @ np.diag(rng.uniform(.5, 1.5, a))
        DA /= np.linalg.norm(DA, axis=0)
        q = lambda k: np.linalg.qr(rng.standard_normal((a, k)))[0]
        F = q(2)
        H = q(2)
        A1, A2 = np.arange(18), np.arange(18, 36)
        Fh = {s: np.linalg.qr(DA[:, idx])[0] @ np.linalg.svd(np.linalg.qr(DA[:, idx])[0].T @ F)[0][:, :2]
              for s, idx in ((1, A1), (2, A2))}
        fr = {"DA": DA, "A1": A1, "A2": A2, "rand": np.stack([q(2) for _ in range(50)]),
              "fitm": np.stack([q(2) for _ in range(20)])}
        for nm in NAMED:
            fr[f"U_{nm}"] = F if nm.startswith("F") and nm != "F1" else (F[:, :1] if nm == "F1" else q(2))
        fr["U_F_A1"], fr["U_F_A2"], fr["U_H_VA_sun"] = Fh[1], Fh[2], H
        tasks = [f"V{i}" for i in range(12)] + [f"N{i}" for i in range(12)]
        meta = {"anchors": {}}
        y_full, halves = {}, {}
        for i, t in enumerate(tasks):
            side = 1 + i % 2
            pool = A1 if side == 1 else A2
            meta["anchors"][t] = {"side": side, "sets": [sorted(rng.choice(pool, 4, replace=False).tolist())
                                                         for _ in range(3)]}
            g = (F if truth == "T2" else H) @ rng.standard_normal(2)
            y0 = DA.T @ g
            y_full[t] = (y0 + .3 * y0.std() * rng.standard_normal(a)).tolist()
            halves[t] = (y_full[t], y_full[t])
        effA = {t: {i: y_full[t][i] for i in range(a)} for t in tasks}
        pred, null = phase_A(fr, meta, effA, tasks)
        pred = json.loads(json.dumps(pred, default=float))   # same round trip as predictions_v4.json
        res = final(fr, pred, null, tasks, y_full, halves, np.random.default_rng(1))
        v = verdict_text(res)
        print(truth, v, round(res["primary"]["F_vs_H_VA_sun"]["S"], 3), res["primary"]["F_vs_random"]["p_emp"])
        ok &= (v.startswith("PASS") if truth == "T2" else not v.startswith("PASS"))
    print("SELFTEST_OK" if ok else "SELFTEST_FAIL")
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=("A", "final"))
    ap.add_argument("--frozen")
    ap.add_argument("--eff_dir", help="directory with valid_*.json and eff_<task>_<A|B>.json")
    ap.add_argument("--eligible", help="v4 p3k_eligibility.json")
    ap.add_argument("--plan", help="p3k_v4_task_plan.json")
    ap.add_argument("--out", help="verdict json (phase final)")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        raise SystemExit(selftest())
    fz = Path(a.frozen)
    fr = dict(np.load(fz / "frozen_v4.npz"))
    meta = json.load(open(fz / "frozen_v4.json"))
    plan = json.load(open(a.plan))
    el = json.load(open(a.eligible))["eligible"]
    ed = Path(a.eff_dir)
    enter = {t: json.load(open(ed / f"valid_{t}.json"))["enter"] for t in el}
    valid = [t for t in sorted(el, key=lambda t: (t[0] != "V", int(t[1:]))) if all(enter[t].values())]
    cov = coverage(valid, plan)
    effA = {}
    for t in valid:
        j = json.load(open(ed / f"eff_{t}_A.json"))
        effA[t] = dict(zip(j["dir_index"], j["y"]))
    if a.phase == "A":
        pf = fz / "predictions_v4.json"
        assert not pf.exists(), "phase-A predictions are written once"
        if not cov["ok"]:
            pf.write_text(json.dumps({"coverage": cov, "verdict": "NOT_DECIDED_TASK_COVERAGE"}, indent=1))
        else:
            pred, null = phase_A(fr, meta, effA, valid)
            nz = fz / "predictions_v4_null.npz"
            np.savez(nz, **{f"{k}_{t}": null[k][i] for k in null for i, t in enumerate(valid)})
            pf.write_text(json.dumps({"coverage": cov, "valid": valid, "frozen_sha256": sha(fz / "frozen_v4.npz"),
                                      "null_sha256": sha(nz), "pred": pred}, default=float))
        (fz / "predictions_v4.sha256").write_text(f"{sha(pf)}  predictions_v4.json\n")
        print(json.dumps(cov))
        return
    P = json.load(open(fz / "predictions_v4.json"))
    assert sha(fz / "predictions_v4.json") == (fz / "predictions_v4.sha256").read_text().split()[0]
    nz = np.load(fz / "predictions_v4_null.npz")
    null = {k: [nz[f"{k}_{t}"] for t in P["valid"]] for k in ("rand", "fitm")}
    y_full, halves = {}, {}
    for t in P["valid"]:
        jA, jB = json.load(open(ed / f"eff_{t}_A.json")), json.load(open(ed / f"eff_{t}_B.json"))
        y, ye, yo = np.full(36, np.nan), np.full(36, np.nan), np.full(36, np.nan)
        for j in (jA, jB):
            y[j["dir_index"]], ye[j["dir_index"]], yo[j["dir_index"]] = j["y"], j["y_even"], j["y_odd"]
        assert not np.isnan(y).any(), t
        y_full[t], halves[t] = y.tolist(), (ye.tolist(), yo.tolist())
    res = final(fr, P["pred"], null, P["valid"], y_full, halves, np.random.default_rng(SEED_BOOT))
    res["coverage"], res["verdict"] = P["coverage"], verdict_text(res)
    res["predictions_sha256"] = sha(fz / "predictions_v4.json")
    Path(a.out).write_text(json.dumps(res, indent=1, default=float))
    print(res["verdict"], json.dumps({k: res[k] for k in ("primary", "holdout")}, default=float)[:3000])


if __name__ == "__main__":
    main()
