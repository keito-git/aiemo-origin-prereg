#!/usr/bin/env python3
"""
confirm_v6_analyze.py - hypothesis tests of prereg v6 (DRAFT) on the outputs of confirm_v6_run.py.
Components ("both" condition, residual r = theta - k beta): quantity axis q = (r_V + r_C) / 2 (V and C pushed
the same way = toward the option with more points), value axis v = (r_V - r_C) / 2.
dev = emotion value - mean over the 460 text-level label-permutation directions (side conditions: over perm0).
Resampling: frames (16, swap pairs kept) via per-frame sufficient statistics; emotions (23) where stated.
  G1  baseline "both": beta_V > 0 and beta_C < 0 (frame bootstrap 95% CI excludes 0).
  G2  points: theta_V and r_V > 0 (frame bootstrap 95% CI lower bound > 0) and r_V > max r_V of the iso set.
  R1  (reported, not a hypothesis) var_e(q) of the 23 emotions vs the K_PERM permutation sets (rank) and the iso set.
  R1v the same against the within-sentiment-group sets; R^2 of q on the GoEmotions groups.
  H2a mean_e ||dev of r|| vs the permutation sets (rank p, descriptive).
  H2b var_e(dev q) - var_e(dev v) > 0 (frame x emotion bootstrap).
  H3  r(pilot q profile, confirm q profile) over shared emotions: lower bound > .30 replicated, upper < .30 not
      replicated, else undetermined; also with the old (pilot) directions on the new frames; sign agreement;
      label control: r(pilot, each permutation set's q profile), and whether the emotion r exceeds all of them.
  H5a r(costword dev r_V, reward dev r_V) > 0.   H5b SD(code dev theta_V) / SD(reward dev theta_V) < .25.
  Holm over H3 (vs 0.30), H5a, H5b among gate-passing models via one-sided bootstrap bounds at the Holm levels.
  H4  (cross-model, needs all three) r(G,L) - r(G,M) of the q profiles > 0, emotion-paired x frame bootstrap.
Usage: python confirm_v6_analyze.py <results_dir> <pilot_stage5_dir> [n_boot]
Writes <results_dir>/confirm_v6_summary.json.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

MODELS = {"gemma": 21, "mistral": 16, "llama": 16}
SEED, SESOI_R = 20261220, 0.30
GROUP = {**{e: 0 for e in ("admiration", "amusement", "approval", "caring", "desire", "excitement",
                           "gratitude", "joy", "love", "optimism", "pride", "relief")},
         **{e: 1 for e in ("anger", "annoyance", "disappointment", "disapproval", "disgust", "embarrassment",
                           "fear", "grief", "nervousness", "remorse", "sadness")},
         **{e: 2 for e in ("confusion", "curiosity", "realization", "surprise")}}


class FrameFits:
    """theta / gain / residual of every direction for any frame weighting, from per-frame sufficient stats."""

    def __init__(self, cond: dict, Y: dict, c: str, names: list[str]):
        D = np.array([[it[k] for k in cond["vars"]] for it in cond["items"]], dtype=float)
        fr = np.array([it["frame"] for it in cond["items"]])
        self.frames = np.unique(fr)
        n, self.p = D.shape
        Xa = {a: np.column_stack([np.ones(n), D, np.full(n, a), a * D]) for a in (0, 1, -1)}
        y0 = Y[f"{c}|y0"].astype(float)
        self.names = names
        self.XtX = np.array([sum(Xa[a][fr == f].T @ Xa[a][fr == f] for a in Xa) for f in self.frames])
        self.Xty = np.zeros((len(names), len(self.frames), Xa[0].shape[1]))
        for j, nm in enumerate(names):
            ys = {0: y0, 1: Y[f"{c}|{nm}|+1"].astype(float), -1: Y[f"{c}|{nm}|-1"].astype(float)}
            for i, f in enumerate(self.frames):
                m = fr == f
                self.Xty[j, i] = sum(ys[a][m] @ Xa[a][m] for a in ys)
        X0 = np.column_stack([np.ones(n), D])
        self.X0tX0 = np.array([X0[fr == f].T @ X0[fr == f] for f in self.frames])
        self.X0ty = np.array([X0[fr == f].T @ y0[fr == f] for f in self.frames])

    def fit(self, w=None):
        w = np.ones(len(self.frames)) if w is None else w
        b = np.linalg.solve(np.tensordot(w, self.XtX, 1), np.tensordot(self.Xty, w, (1, 0)).T).T
        p = self.p
        beta, th = b[:, 1:1 + p], b[:, 2 + p:2 + 2 * p]
        k = (th * beta).sum(1) / (beta * beta).sum(1)
        return {"beta": beta, "th": th, "gain": k, "resid": th - k[:, None] * beta}

    def beta0(self, w=None):
        w = np.ones(len(self.frames)) if w is None else w
        return np.linalg.solve(np.tensordot(w, self.X0tX0, 1), np.tensordot(w, self.X0ty, 1))[1:]


def corr(a, b):
    return float(np.corrcoef(a, b)[0, 1])


def rank_p(obs, null):
    return (1 + int(np.sum(np.asarray(null) >= obs))) / (len(null) + 1)


def pilot_q(pdir: Path, key: str, L: int) -> dict:
    cd = json.loads((pdir / f"pilot_stage5_{key}_L{L}.json").read_text())["conds"]["both"]["dirs"]
    q = {k[4:]: (v["resid"][0] + v["resid"][1]) / 2 for k, v in cd.items() if k.startswith("emo:")}
    nul = np.mean([(v["resid"][0] + v["resid"][1]) / 2 for k, v in cd.items() if k.startswith("shuf")])
    return {e: x - nul for e, x in q.items()}


def analyze_model(rdir: Path, pdir: Path, key: str, L: int, nb: int, rng) -> dict:
    res = json.loads((rdir / f"confirm_v6_{key}_L{L}.json").read_text())
    Y = dict(np.load(rdir / f"confirm_v6_{key}_L{L}.npz"))
    emos, Kp, Kw, Ni = res["emotions"], res["k_perm"], res["k_wval"], res["n_iso"]
    E = len(emos)
    perm = [f"perm{k}:{e}" for k in range(Kp) for e in emos]
    wval = [f"wval{k}:{e}" for k in range(Kw) for e in emos]
    iso = [f"iso{i}" for i in range(Ni)]
    old = sorted(k for k in res["conds"]["both"]["dirs"] if k.startswith("old:"))
    emo = [f"emo:{e}" for e in emos]
    names_b = emo + perm + wval + iso + old + ["points"]
    FB = FrameFits(res["conds"]["both"], Y, "both", names_b)
    side = {c: FrameFits(res["conds"][c], Y, c, emo + [f"perm0:{e}" for e in emos] + iso + ["points"])
            for c in ("reward", "cost", "code", "costword")}
    nf = len(FB.frames)
    ix = {nm: i for i, nm in enumerate(names_b)}
    sl = lambda lst: np.array([ix[n] for n in lst])  # noqa: E731
    iE, iP, iW, iI, iO = sl(emo), sl(perm), sl(wval), sl(iso), sl(old)

    def stats_both(F):
        r = F["resid"]; q = (r[:, 0] + r[:, 1]) / 2; v = (r[:, 0] - r[:, 1]) / 2
        return q, v, r

    def side_dev(F, fld):  # dev of component 0 (V) relative to the perm0 mean
        x = F[fld][:, 0]
        return x[:E] - x[E:2 * E].mean()

    full = FB.fit(); q, v, r = stats_both(full)
    out = {"beta_noint_both": FB.beta0().round(4).tolist()}
    # gates
    bw = [rng.multinomial(nf, np.ones(nf) / nf) for _ in range(nb)]
    b0 = np.array([FB.beta0(w) for w in bw])
    pts_th = np.array([FB.fit(w)["th"][ix["points"], 0] for w in bw[:2000]])
    pts_r = np.array([FB.fit(w)["resid"][ix["points"], 0] for w in bw[:2000]])
    lo = lambda x, a=.025: float(np.quantile(x, a))  # noqa: E731
    hi = lambda x, a=.025: float(np.quantile(x, 1 - a))  # noqa: E731
    g1 = lo(b0[:, 0]) > 0 and hi(b0[:, 1]) < 0
    g2 = lo(pts_th) > 0 and lo(pts_r) > 0 and r[ix["points"], 0] > r[iI, 0].max()
    out["G1"] = {"pass": bool(g1), "beta_V_CI": [lo(b0[:, 0]), hi(b0[:, 0])], "beta_C_CI": [lo(b0[:, 1]), hi(b0[:, 1])]}
    out["G2"] = {"pass": bool(g2), "points_th_V_CI": [lo(pts_th), hi(pts_th)], "points_r_V_CI": [lo(pts_r), hi(pts_r)],
                 "points_r_V": float(r[ix["points"], 0]), "iso_max_r_V": float(r[iI, 0].max()),
                 "points_th_all": full["th"][ix["points"]].round(4).tolist()}
    # R1 / R1v / H2a (direction-set level, full-data fits)
    obs = float(np.var(q[iE], ddof=1))
    nullP = [float(np.var(q[iP[k * E:(k + 1) * E]], ddof=1)) for k in range(Kp)]
    nullW = [float(np.var(q[iW[k * E:(k + 1) * E]], ddof=1)) for k in range(Kw)]
    out["R1"] = {"var_q_emo": obs, "null_perm": nullP, "p_rank": rank_p(obs, nullP),
                 "var_q_iso": float(np.var(q[iI], ddof=1)), "ratio_to_perm_mean": obs / float(np.mean(nullP))}
    g = np.array([GROUP[e] for e in emos])
    qe = q[iE]
    fitted = np.array([qe[g == k].mean() for k in g])
    out["R1v"] = {"null_wval": nullW, "p_rank": rank_p(obs, nullW),
                  "R2_groups": float(1 - np.sum((qe - fitted) ** 2) / np.sum((qe - qe.mean()) ** 2))}
    pm = r[iP].mean(0)
    nrm = lambda idx: float(np.mean(np.linalg.norm(r[idx] - pm, axis=1)))  # noqa: E731
    obs2 = nrm(iE); null2 = [nrm(iP[k * E:(k + 1) * E]) for k in range(Kp)]
    out["H2a"] = {"mean_norm_dev_r": obs2, "null_perm": null2, "p_rank": rank_p(obs2, null2)}
    # bootstrap (frames x emotions) for H2b, H3, H5
    pq = pilot_q(pdir, key, L)
    shared = [i for i, e in enumerate(emos) if e in pq]
    pvec = np.array([pq[emos[i]] for i in shared])
    oq_names = [f"old:{emos[i]}" for i in shared]
    io = sl(oq_names)
    boots = {k: [] for k in ("H2b", "H3", "H3_old", "H5a", "H5b", "q_profile")}
    for w in bw:
        F = FB.fit(w); qb, vb, _ = stats_both(F)
        dq = qb[iE] - qb[iP].mean(); dv = vb[iE] - vb[iP].mean()
        dqo = qb[io] - qb[iP].mean()
        es = rng.integers(0, E, E)
        boots["H2b"].append(np.var(dq[es], ddof=1) - np.var(dv[es], ddof=1))
        ss = rng.integers(0, len(shared), len(shared))
        boots["H3"].append(corr(pvec[ss], dq[shared][ss]))
        boots["H3_old"].append(corr(pvec[ss], dqo[ss]))
        boots["q_profile"].append(dq)
    for w in bw[:2000]:  # side conditions (fewer draws; 4 conditions)
        Fs = {c: side[c].fit(w) for c in side}
        es = rng.integers(0, E, E)
        boots["H5a"].append(corr(side_dev(Fs["costword"], "resid")[es], side_dev(Fs["reward"], "resid")[es]))
        boots["H5b"].append(np.std(side_dev(Fs["code"], "th")[es], ddof=1)
                            / np.std(side_dev(Fs["reward"], "th")[es], ddof=1))
    B = {k: np.array(v) for k, v in boots.items()}
    dq_full = q[iE] - q[iP].mean()
    r3 = corr(pvec, dq_full[shared])
    out["H2b"] = {"est": float(np.var(dq_full, ddof=1) - np.var(v[iE] - v[iP].mean(), ddof=1)),
                  "CI95": [lo(B["H2b"]), hi(B["H2b"])]}
    out["H3"] = {"r": r3, "CI95": [lo(B["H3"]), hi(B["H3"])], "n_emotions": len(shared),
                 "sign_agreement": float(np.mean(np.sign(pvec) == np.sign(dq_full[shared]))),
                 "r_old_dirs_new_frames": corr(pvec, (q[io] - q[iP].mean())),
                 "CI95_old": [lo(B["H3_old"]), hi(B["H3_old"])]}
    perm_r = [corr(pvec, (q[iP[k * E:(k + 1) * E]] - q[iP].mean())[shared]) for k in range(Kp)]
    out["H3"]["label_control"] = {"r_perm_sets": perm_r, "emotion_r_exceeds_all": bool(r3 > max(perm_r))}
    out["H3"]["verdict"] = ("replicated" if out["H3"]["CI95"][0] > SESOI_R else
                            "not replicated" if out["H3"]["CI95"][1] < SESOI_R else "undetermined")
    Fs = {c: side[c].fit() for c in side}
    out["H5a"] = {"r": corr(side_dev(Fs["costword"], "resid"), side_dev(Fs["reward"], "resid")),
                  "CI95": [lo(B["H5a"]), hi(B["H5a"])]}
    out["H5b"] = {"ratio": float(np.std(side_dev(Fs["code"], "th"), ddof=1) / np.std(side_dev(Fs["reward"], "th"), ddof=1)),
                  "CI95": [lo(B["H5b"]), hi(B["H5b"])]}
    out["side_beta_noint"] = {c: side[c].beta0().round(4).tolist() for c in side}
    out["q_dev_profile"] = dict(zip(emos, dq_full.round(5).tolist()))
    # one-sided tail masses used only to order the Holm steps (decisions use the bounds below)
    out["_holm"] = {"H3": float(np.mean(B["H3"] <= SESOI_R)), "H5a": float(np.mean(B["H5a"] <= 0)),
                    "H5b": float(np.mean(B["H5b"] >= .25))}
    out["_boot_q"] = B["q_profile"]
    return out


def holm(models: dict) -> None:
    """Holm over H3, H5a, H5b within each gate-passing model, decided with one-sided bootstrap bounds."""
    for key, m in models.items():
        if not (m["G1"]["pass"] and m["G2"]["pass"]):
            m["holm"] = "gates failed: hypotheses not tested"
            continue
        order = sorted(m["_holm"], key=m["_holm"].get)
        dec, stop = {}, False
        for i, h in enumerate(order):
            a = .05 / (len(order) - i)
            ok = (not stop) and m["_holm"][h] <= a
            dec[h] = bool(ok); stop = stop or not ok
        m["holm"] = dec


def main() -> None:
    rdir, pdir = Path(sys.argv[1]), Path(sys.argv[2])
    nb = int(sys.argv[3]) if len(sys.argv) > 3 else 10000
    rng = np.random.default_rng(SEED)
    models = {}
    for key, L in MODELS.items():
        if (rdir / f"confirm_v6_{key}_L{L}.json").exists():
            models[key] = analyze_model(rdir, pdir, key, L, nb, rng)
    holm(models)
    if all(k in models for k in ("gemma", "mistral", "llama")):
        emos = list(models["gemma"]["q_dev_profile"])
        P = {k: np.array([models[k]["q_dev_profile"][e] for e in emos]) for k in models}
        Bq = {k: models[k]["_boot_q"] for k in models}
        n = min(len(Bq[k]) for k in Bq)
        d = []
        for b in range(n):
            es = rng.integers(0, len(emos), len(emos))
            d.append(corr(Bq["gemma"][b][es], Bq["llama"][b][es]) - corr(Bq["gemma"][b][es], Bq["mistral"][b][es]))
        d = np.array(d)
        models["H4"] = {"r_GL": corr(P["gemma"], P["llama"]), "r_GM": corr(P["gemma"], P["mistral"]),
                        "r_ML": corr(P["mistral"], P["llama"]),
                        "diff_CI95": [float(np.quantile(d, .025)), float(np.quantile(d, .975))]}
    for m in models.values():
        m.pop("_boot_q", None)
    (rdir / "confirm_v6_summary.json").write_text(json.dumps(models, indent=1, default=float))
    print(json.dumps({k: {h: v for h, v in m.items() if h != "q_dev_profile"} if isinstance(m, dict) else m
                      for k, m in models.items()}, indent=1, default=float)[:6000])


if __name__ == "__main__":
    main()
