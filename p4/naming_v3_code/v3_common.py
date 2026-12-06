"""
v3_common.py – CPU-only logic of the P4 v3 naming run (prereg v3 draft, 2026-12-06,
02_設計/06_事前登録_v3_draft_20261206.md). Section numbers (§) refer to that draft.

GPU scripts (build_d_direction.py, run_ratings_v3.py, run_group_b_d.py) only produce
per-prompt arrays; every statistic is computed here so that it can be unit-tested on
synthetic data (cpu_unit_tests_v3.py).

Array conventions
  delta[d, r, s]   : steered − unsteered rating score of direction d, rating r, scenario s
  means[d, r]      : (weighted) mean of delta over scenarios
  sd_rand[r]       : SD over the 1,000 random directions of means[rand, r] (ddof=1)
  sig[d, r]        : means[d, r] / sd_rand[r]   (§3 "署名")
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import rankdata

# ── constants (§3, §4) ────────────────────────────────────────────────────────
SCEN_SEED      = 20261206          # §3: 19 scenarios per candidate
N_PER_CAND     = 19
N_BOOT         = 10_000            # §4 gate 2
BOOT_SEED      = 20261207          # raw gate 2: BOOT_SEED, residual: +1, group-B descriptive gate 2: +11
SPLIT_SEED     = 20261208          # §6 Qwen split-half identifiability
N_SPLITS       = 10
SELFMATCH_MIN  = 9                 # ≥ 9/10
GATE1_THRESH   = 0.60
GATE3_PCT      = 95
PAIR_THRESH    = 0.70              # §4 confusable pair (Qwen stage, raw signature)
PR_MIN         = 2.0               # §6: effective dimensionality ≤ 2 → weaken claim
CANDIDATE_D    = "D"

# D stimuli: copied into this code dir from 02_設計/D_desirability_stimuli_v1.json before
# publication (the sha256 is recorded by build_d_direction.py).
D_STIMULI_PATH = Path(__file__).resolve().parent / "D_desirability_stimuli_v1.json"
NRC_VAD_PATH   = Path("/root/aiemo/p3/data/nrc/NRC-VAD-Lexicon-v2.1/Unigrams/"
                      "unigrams-NRC-VAD-Lexicon-v2.1.txt")
V2_BIDI_IDS    = Path("/root/aiemo/results/p4_main_olmo_v1/bidi_scenario_ids.json")

# §3: three non-emotional ratings (verbatim from the draft; not part of the signatures)
NONEMO_QUESTIONS: dict[str, str] = {
    "people": ("How many people are involved in this situation?\n"
               "1 = one person\n"
               "9 = a very large number of people\n"
               "Answer with one digit:"),
    "duration": ("How long does this situation probably last?\n"
                 "1 = a few seconds\n"
                 "9 = many years\n"
                 "Answer with one digit:"),
    "objects": ("How much does this situation involve physical objects?\n"
                "1 = not at all\n"
                "9 = almost entirely\n"
                "Answer with one digit:"),
}
NONEMO_TYPES = [("nonemo", k) for k in NONEMO_QUESTIONS]


# ── §3 scenario selection ─────────────────────────────────────────────────────

def select_scenarios_v3(
    medium: dict[str, list[str]],
    bidi_ids: list[dict],
    n_per: int = N_PER_CAND,
    seed: int = SCEN_SEED,
) -> list[dict]:
    """Exclude the 60 scenarios of the v2 bidirectional check, then draw n_per
    scenarios per candidate without replacement. One generator, candidates visited
    in sorted order (A, Ag, C, G, R, S, U, V); indices sorted within a candidate.
    Returns [{"cand", "idx", "context"}] in that order (candidate-major)."""
    excl = {(d["cand"], int(d["idx"])) for d in bidi_ids}
    rng = np.random.default_rng(seed)
    out: list[dict] = []
    for cand in sorted(medium):
        pool = [i for i in range(len(medium[cand])) if (cand, i) not in excl]
        if len(pool) < n_per:
            raise ValueError(f"{cand}: only {len(pool)} unused scenarios < {n_per}")
        pick = sorted(int(i) for i in rng.choice(pool, size=n_per, replace=False))
        out += [{"cand": cand, "idx": i, "context": medium[cand][i]} for i in pick]
    return out


def strata_of(scen: list[dict]) -> np.ndarray:
    """Integer stratum (candidate) per scenario, in scenario order."""
    cands = sorted({s["cand"] for s in scen})
    return np.array([cands.index(s["cand"]) for s in scen], dtype=np.int64)


# ── §3 rating types ───────────────────────────────────────────────────────────

def v3_rating_types(bidi_types_29: list) -> list:
    """29 emotion ratings (v2 order: valence, arousal, 27 cat) + 3 non-emotional."""
    assert len(bidi_types_29) == 29, len(bidi_types_29)
    return list(bidi_types_29) + list(NONEMO_TYPES)


def emo_index(rating_types: list) -> np.ndarray:
    return np.array([i for i, rt in enumerate(rating_types) if rt[0] != "nonemo"])


def cat_index(rating_types: list) -> np.ndarray:
    return np.array([i for i, rt in enumerate(rating_types) if rt[0] == "cat"])


def nonemo_index(rating_types: list) -> np.ndarray:
    return np.array([i for i, rt in enumerate(rating_types) if rt[0] == "nonemo"])


# ── NRC VAD v2.1 valence ──────────────────────────────────────────────────────

def load_nrc_valence(path: Path | str, labels: list[str]) -> np.ndarray:
    """NRC-VAD v2.1 unigrams file: header 'term\\tvalence\\tarousal\\tdominance',
    tab-separated, valence in [-1, 1]. Returns the valence of each label in order.
    Raises if any label is missing (no silent fallback)."""
    val: dict[str, float] = {}
    with open(path, encoding="utf-8") as f:
        header = f.readline().rstrip("\n").split("\t")
        if header[:2] != ["term", "valence"]:
            raise ValueError(f"unexpected NRC header: {header}")
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) >= 2:
                val[parts[0]] = float(parts[1])
    missing = [l for l in labels if l not in val]
    if missing:
        raise KeyError(f"NRC VAD valence missing for labels: {missing}")
    return np.array([val[l] for l in labels], dtype=np.float64)


# ── §3 signatures ─────────────────────────────────────────────────────────────

def weighted_means(delta: np.ndarray, w: np.ndarray | None = None) -> np.ndarray:
    """delta (..., n_scen) -> mean over scenarios; w = bootstrap counts (n_scen,)."""
    if w is None:
        return delta.mean(axis=-1)
    return np.tensordot(delta, w, axes=([delta.ndim - 1], [0])) / float(w.sum())


def scale_by_random(means: np.ndarray, rand_means: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """sig = means / SD over random directions (ddof=1); SD 0 -> signature 0."""
    sd = rand_means.std(axis=0, ddof=1)
    safe = np.where(sd > 0, sd, 1.0)
    return np.where(sd > 0, means / safe, 0.0), sd


def residualize_on_valence(sig_cat: np.ndarray, valence: np.ndarray) -> np.ndarray:
    """§3 residual signature: for each direction (row), OLS with intercept of its 27 cat
    values on the human valence of the 27 labels; returns the residuals (same shape)."""
    X = np.column_stack([np.ones_like(valence), valence])        # (27, 2)
    P = X @ np.linalg.pinv(X)                                      # hat matrix (27, 27)
    M = np.eye(len(valence)) - P
    return sig_cat @ M.T


def residualize_rows(sig: np.ndarray, covs: np.ndarray) -> np.ndarray:
    """Row-wise OLS with intercept of sig[d] on per-direction covariates covs[d]
    (covs: (n_dirs, n_dims, k)); used by the robustness analyses (§6)."""
    out = np.empty_like(sig, dtype=np.float64)
    for d in range(sig.shape[0]):
        X = np.column_stack([np.ones(sig.shape[1]), covs[d]])
        beta, *_ = np.linalg.lstsq(X, sig[d], rcond=None)
        out[d] = sig[d] - X @ beta
    return out


def spearman_rows(a: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Spearman r between vector a and each row of B (average ranks; NaN -> 0)."""
    ra = rankdata(a)
    RB = rankdata(B, axis=1) if B.ndim == 2 else rankdata(B)[None, :]
    ra = ra - ra.mean()
    RB = RB - RB.mean(axis=1, keepdims=True)
    num = RB @ ra
    den = np.sqrt((RB ** 2).sum(axis=1) * (ra ** 2).sum())
    with np.errstate(invalid="ignore", divide="ignore"):
        r = np.where(den > 0, num / den, 0.0)
    return r


def spearman_matrix(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    return np.stack([spearman_rows(A[i], B) for i in range(A.shape[0])])


# ── §4 gates ──────────────────────────────────────────────────────────────────

def holm_pass(pvals: dict[str, float], alpha: float = 0.05) -> bool:
    if not pvals:
        return True
    ps = sorted(pvals.values())
    m = len(ps)
    return all(p < alpha / (m - k) for k, p in enumerate(ps))


def pair_partner(best: str, pairs: list[tuple[str, str]]) -> str | None:
    for a, b in pairs:
        if best == a:
            return b
        if best == b:
            return a
    return None


def observed_gates(
    e_sig: np.ndarray,          # (n_dims,)
    cand_sig: np.ndarray,       # (n_cand, n_dims)
    rand_sig: np.ndarray,       # (1000, n_dims)
    cand_names: list[str],
) -> dict:
    """Gate 1 and gate 3 (§4) on observed signatures. Gate 3 (§8-1) requires r(e, X)
    to exceed BOTH the 95th pct of r(e, rand_k) and the 95th pct of r(rand_k, X)."""
    r = spearman_rows(e_sig, cand_sig)
    best_j = int(np.argmax(r))                       # ties -> first in cand_names
    ties = [cand_names[j] for j in range(len(r)) if np.isclose(r[j], r[best_j]) and j != best_j]
    r_null = spearman_rows(e_sig, rand_sig)
    thr_a = float(np.percentile(r_null, GATE3_PCT))
    r_null_v2 = spearman_rows(cand_sig[best_j], rand_sig)
    thr_b = float(np.percentile(r_null_v2, GATE3_PCT))
    return {
        "all_r": {c: round(float(v), 4) for c, v in zip(cand_names, r)},
        "best_cand": cand_names[best_j], "best_j": best_j, "best_r": float(r[best_j]),
        "ties_with_best": ties,
        "gate1_pass": bool(r[best_j] >= GATE1_THRESH),
        "gate3_thresh_a_r_e_rand": thr_a, "gate3_thresh_b_r_rand_X": thr_b,
        "gate3_thresh": max(thr_a, thr_b),
        "gate3_pass": bool(r[best_j] > thr_a and r[best_j] > thr_b),
    }


def stratified_counts(strata: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """One stratified bootstrap draw: resample with replacement within each stratum;
    returns counts per scenario (n_scen,)."""
    w = np.zeros(len(strata), dtype=np.float64)
    for k in np.unique(strata):
        idx = np.flatnonzero(strata == k)
        pick = rng.choice(idx, size=len(idx), replace=True)
        np.add.at(w, pick, 1.0)
    return w


def bootstrap_gate2(
    e_delta: np.ndarray,        # (n_rt, n_scen)
    cand_delta: np.ndarray,     # (n_cand, n_rt, n_scen)
    rand_delta: np.ndarray,     # (n_rand, n_rt, n_scen)
    strata: np.ndarray,
    dims_fn,                    # sig (n_dirs, n_rt) -> signature (n_dirs, n_dims)
    best_j: int,
    rv_idx: tuple[int, int] | None = None,
    n_boot: int = N_BOOT,
    seed: int = BOOT_SEED,
) -> dict:
    """§4 gate 2: stratified scenario bootstrap. Each replicate recomputes all means,
    the random SD and the signatures from the resampled scenarios (same draw for every
    direction). p[j] = fraction of replicates with r(e, best) − r(e, j) ≤ 0.
    If rv_idx = (R, V) is given, also returns the bootstrap of the no-intercept
    regression of e on sig(R) − sig(V) (v2 §6 R–V rule)."""
    rng = np.random.default_rng(seed)
    n_cand = cand_delta.shape[0]
    le0 = np.zeros(n_cand, dtype=np.int64)
    betas = np.full(n_boot, np.nan) if rv_idx is not None else None
    for b in range(n_boot):
        w = stratified_counts(strata, rng)
        rm = weighted_means(rand_delta, w)
        dm = weighted_means(np.concatenate([e_delta[None], cand_delta]), w)
        sig, _ = scale_by_random(dm, rm)
        s = dims_fn(sig)
        r = spearman_rows(s[0], s[1:])
        le0 += (r[best_j] - r) <= 0
        if rv_idx is not None:
            d = s[1 + rv_idx[0]] - s[1 + rv_idx[1]]
            dd = float(d @ d)
            betas[b] = float(d @ s[0]) / dd if dd > 1e-15 else np.nan
    p = le0 / float(n_boot)
    p[best_j] = 0.0
    out = {"p": p}
    if betas is not None:
        out["rv_betas"] = betas
    return out


def rv_side(beta_obs: float, betas: np.ndarray) -> dict:
    bb = betas[~np.isnan(betas)]
    lo, hi = (float(np.percentile(bb, 2.5)), float(np.percentile(bb, 97.5))) if len(bb) else (np.nan, np.nan)
    side = "R" if lo > 0 else ("V" if hi < 0 else "not_separated")
    return {"beta_obs": round(float(beta_obs), 4), "ci_lo": round(lo, 4), "ci_hi": round(hi, 4),
            "ci_width": round(hi - lo, 4), "n_valid_boot": int(len(bb)), "side": side}


def name_from_gates(
    obs: dict, pvals: dict[str, float], partner: str | None,
    rv: dict | None, nnls_fn=None,
) -> str:
    """Name for one signature (v2 §6 rules, 9 candidates incl. D)."""
    g2 = holm_pass(pvals)
    best = obs["best_cand"]
    if obs["gate1_pass"] and obs["gate3_pass"] and g2:
        if best in ("R", "V") and partner is not None:
            return "V_type" if (rv is not None and rv["side"] == "V") else "RV_type"
        if best == "R":
            return "RV_type"       # R never gets a standalone name (v2 §6)
        return f"{best}_type"
    if obs["gate1_pass"] and obs["gate3_pass"] and not g2:
        return nnls_fn() if nnls_fn is not None else "mixed"
    if not obs["gate3_pass"]:
        return "unnamed"
    return "unnamed_gate1_fail"


# ── §5 decision ───────────────────────────────────────────────────────────────

def decide_v_type(raw_name: str, resid_name: str, groupb_r_v: float | None,
                  bidi_pass: bool, d_valid: bool = True) -> dict:
    """§5: V type needs (1) raw V_type, (2) residual V_type, (4) bidirectional pass;
    then (3) group-B gate 1 r(e, V) ≥ .60, otherwise 保留 (hold)."""
    c1, c2, c4 = raw_name == "V_type", resid_name == "V_type", bool(bidi_pass)
    c3 = None if groupb_r_v is None else bool(groupb_r_v >= GATE1_THRESH)
    conds = {"1_raw": c1, "2_residual": c2, "3_groupB_gate1": c3, "4_bidirectional": c4}
    if not d_valid:
        return {"decision": "not_testable_D_invalid", "conditions": conds}
    if not (c1 and c2 and c4):
        return {"decision": "not_V_type", "conditions": conds,
                "failed": [k for k, v in conds.items() if v is False]}
    if c3 is None:
        return {"decision": "V_type_without_groupB", "conditions": conds}
    if not c3:
        return {"decision": "hold", "conditions": conds}     # 保留
    return {"decision": "V_type", "conditions": conds}


def final_hv(olmo: dict | None, llama: dict | None, dv_distinguishable: bool | None) -> str:
    """§1: confirmed only if Llama (confirmation) and OLMo (replication) are V_type."""
    if dv_distinguishable is False:
        return "H-V not testable (D and V not distinguishable on Qwen)"
    lo = (llama or {}).get("decision")
    ol = (olmo or {}).get("decision")
    if lo == "V_type" and ol == "V_type":
        return "confirmed: V type in both models"
    if lo == "V_type":
        return "V type on Llama only (not confirmed)"
    if ol == "V_type":
        return "V type on OLMo only (not confirmed)"
    return "not confirmed"


# ── §6 Qwen stage ─────────────────────────────────────────────────────────────

def split_half_identifiability(
    cand_delta: np.ndarray,     # (n_cand, n_rt, n_scen)
    rand_delta: np.ndarray,     # (n_rand, n_rt, n_scen)
    strata: np.ndarray,
    dims_fn,
    cand_names: list[str],
    n_splits: int = N_SPLITS,
    seed: int = SPLIT_SEED,
) -> dict:
    """Split the scenarios into two halves within each stratum; compute all signatures
    (random SD from the same half) per half; a candidate self-matches when its half-A
    signature correlates (Spearman) at least as high with its own half-B signature as
    with any other candidate's (v6 rule, Spearman instead of Pearson)."""
    rng = np.random.default_rng(seed)
    n_cand = len(cand_names)
    hits = np.zeros(n_cand, dtype=np.int64)
    self_r = [[] for _ in range(n_cand)]
    for _ in range(n_splits):
        wa = np.zeros(len(strata))
        for k in np.unique(strata):
            idx = rng.permutation(np.flatnonzero(strata == k))
            wa[idx[: len(idx) // 2]] = 1.0
        wb = 1.0 - wa
        sigs = []
        for w in (wa, wb):
            s, _ = scale_by_random(weighted_means(cand_delta, w), weighted_means(rand_delta, w))
            sigs.append(dims_fn(s))
        R = spearman_matrix(sigs[0], sigs[1])
        for j in range(n_cand):
            self_r[j].append(float(R[j, j]))
            hits[j] += bool(R[j, j] >= R[j].max())
    return {c: {"n_selfmatch": int(hits[j]), "n_splits": n_splits,
                "pass_9_of_10": bool(hits[j] >= SELFMATCH_MIN),
                "median_self_r": round(float(np.median(self_r[j])), 4)}
            for j, c in enumerate(cand_names)}


def participation_ratio(X: np.ndarray) -> dict:
    """Effective dimensionality of the rows of X (columns centered):
    PR = (Σλ)² / Σλ²; also PC1 loadings and explained share."""
    Xc = X - X.mean(axis=0, keepdims=True)
    _, s, vt = np.linalg.svd(Xc, full_matrices=False)
    lam = s ** 2
    pr = float(lam.sum() ** 2 / (lam ** 2).sum()) if lam.sum() > 0 else 0.0
    return {"participation_ratio": pr, "pc1_share": float(lam[0] / lam.sum()) if lam.sum() > 0 else 0.0,
            "pc1_loadings": vt[0].tolist(), "eigenvalues": lam.tolist()}


def confusable_pairs(corr: np.ndarray, names: list[str], thresh: float = PAIR_THRESH) -> list[tuple[str, str]]:
    out = []
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            if corr[i, j] >= thresh:
                out.append((names[i], names[j]))
    return out


# ── §6 descriptives ───────────────────────────────────────────────────────────

def selectivity_table(cand_sig: np.ndarray, rand_sig: np.ndarray, cand_names: list[str],
                      rating_labels: list[str]) -> dict:
    """Per rating: which candidates move it beyond the random 95th pct of |sig|."""
    thr = np.percentile(np.abs(rand_sig), 95, axis=0)
    above = np.abs(cand_sig) > thr[None, :]
    rows = {}
    for r, lab in enumerate(rating_labels):
        movers = [cand_names[j] for j in range(len(cand_names)) if above[j, r]]
        rows[lab] = {"movers": movers, "n_movers": len(movers),
                     "V_only": movers == ["V"]}
    return {"per_rating": rows,
            "V_only_ratings": [k for k, v in rows.items() if v["V_only"]],
            "nonselective_ratings": [k for k, v in rows.items() if v["n_movers"] >= len(cand_names) - 2]}


def to_jsonable(x: Any) -> Any:
    if isinstance(x, dict):
        return {str(k): to_jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [to_jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, (np.floating,)):
        return float(x)
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.bool_,)):
        return bool(x)
    return x


def write_json(path: Path, obj: Any) -> None:
    path.write_text(json.dumps(to_jsonable(obj), indent=2, ensure_ascii=False))


# ── §1 axis choice ────────────────────────────────────────────────────────────

def select_axis(model: str, axes_npz: Any, axes_meta: dict, emo_dirs: np.ndarray,
                emo_names: list[str]) -> dict:
    """§1: OLMo -> axis 0 as published (sign kept). Llama -> the dev1 axis with the
    largest |cos| with the sun_V emotion direction; its sign is set so that the cos is
    positive (the PCA sign is arbitrary; the flip is recorded and also applied to the
    axis loadings used by the bidirectional score)."""
    n_ret = int(np.asarray(axes_npz["n_retained"]).ravel()[0])
    v = emo_dirs[emo_names.index("sun_V")].astype(np.float64)
    v /= np.linalg.norm(v)
    cos = []
    for i in range(n_ret):
        a = np.asarray(axes_npz[f"axis_{i}_direction"], dtype=np.float64)
        cos.append(float(a @ v / np.linalg.norm(a)))
    if model == "olmo":
        idx, sign = 0, 1
    else:
        idx = int(np.argmax(np.abs(cos)))
        sign = 1 if cos[idx] >= 0 else -1
    return {"axis_idx": idx, "sign": sign, "cos_with_sun_V": [round(c, 4) for c in cos],
            "n_retained": n_ret,
            "rule": "olmo: axis 0 (prereg v3 §1); llama: argmax |cos(axis, sun_V)|, sign -> cos > 0"}


# ── one signature, end to end (§4) ────────────────────────────────────────────

def nnls_top2_names(e_sig: np.ndarray, cand_sig: np.ndarray, cand_names: list[str]) -> str:
    """v2 §6 mixed axis: NNLS on unit-norm candidate signatures, top 2 (R written RV)."""
    from scipy.optimize import nnls
    norms = np.linalg.norm(cand_sig, axis=1)
    X = (cand_sig / np.where(norms > 0, norms, 1.0)[:, None]).T
    coef, _ = nnls(X, e_sig.astype(np.float64))
    order = np.argsort(-coef)
    labels = ["RV" if cand_names[j] == "R" else cand_names[j] for j in order[:2]]
    return f"mixed_{labels[0]}_{labels[1]}"


def name_signature(
    e_delta: np.ndarray, cand_delta: np.ndarray, rand_delta: np.ndarray,
    strata: np.ndarray, dims_fn, cand_names: list[str],
    pairs: list[tuple[str, str]], n_boot: int = N_BOOT, seed: int = BOOT_SEED,
) -> dict:
    """Gates 1–3 + R–V rule + name for one signature definition (dims_fn)."""
    rm = weighted_means(rand_delta)
    dm = weighted_means(np.concatenate([e_delta[None], cand_delta]))
    sig, sd = scale_by_random(dm, rm)
    rsig, _ = scale_by_random(rm, rm)
    s, rs = dims_fn(sig), dims_fn(rsig)
    e_s, c_s = s[0], s[1:]
    obs = observed_gates(e_s, c_s, rs, cand_names)
    best = obs["best_cand"]
    partner = pair_partner(best, pairs)
    rv_idx = ((cand_names.index("R"), cand_names.index("V"))
              if "R" in cand_names and "V" in cand_names else None)
    bs = bootstrap_gate2(e_delta, cand_delta, rand_delta, strata, dims_fn,
                         obs["best_j"], rv_idx=rv_idx, n_boot=n_boot, seed=seed)
    pvals = {cand_names[j]: round(float(bs["p"][j]), 6) for j in range(len(cand_names))
             if j != obs["best_j"] and cand_names[j] != partner}
    rv = None
    if rv_idx is not None:
        d = c_s[rv_idx[0]] - c_s[rv_idx[1]]
        beta_obs = float(d @ e_s) / float(d @ d) if float(d @ d) > 1e-15 else float("nan")
        rv = rv_side(beta_obs, bs["rv_betas"])
    name = name_from_gates(obs, pvals, partner, rv,
                           nnls_fn=lambda: nnls_top2_names(e_s, c_s, cand_names))
    return {**{k: v for k, v in obs.items() if k != "best_j"},
            "gate2_pvals_raw": pvals, "gate2_pass_holm": holm_pass(pvals),
            "pair_partner_excluded_from_gate2": partner, "rv_regression": rv,
            "name": name, "e_sig": e_s, "cand_sig": c_s}


def bidi_score(pc_scores: np.ndarray, x_means29: np.ndarray, rand_means29: np.ndarray,
               dir_to_rating_idx: list[int]) -> dict:
    """v2 §6.1 bidirectional score of the axis when steering with X, and its random null.
    Same formula as common.compute_bidi_axis_scores_batch."""
    sd = rand_means29.std(axis=0, ddof=1)
    w = np.zeros(rand_means29.shape[1])
    for i, r in enumerate(dir_to_rating_idx):
        if r >= 0 and sd[r] > 0:
            w[r] += float(pc_scores[i]) / float(sd[r])
    score = float(x_means29 @ w)
    null = rand_means29 @ w
    thr = float(np.percentile(null, 95))
    return {"score": score, "rand_95th": thr, "pass": bool(score > 0 and score > thr)}
