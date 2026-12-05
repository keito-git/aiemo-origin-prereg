"""
stage3_group_b.py – Stage 3: Group B signatures + naming gates (OLMo-2).
==========================================================================
Prerequisites: stage2_DONE.json present AND its SHA-256 published publicly.

What this script does (requires GPU):
  A. Carry-over test: regress group B signatures of 36 emotion dirs onto axis PC scores
  B. Run each axis direction + each candidate direction + 1000 random on Group B
  C. Naming gates 1–3 (Spearman r ≥ .60; dominant; 95th pctile of random r)
  D. Hierarchical bootstrap (B=10,000) for gate 2
  E. R-V pair rule: check corr ≥ .70, then difference regression if merged
  F. Bidirectional check (§6)
  G. Mixed regression for axes failing gate 2 only
  H. Robustness §8 (chat format, partial results)
  I. Write stage3_DONE.json

Outputs in RESULTS_DIR:
  sig_emotion_b.npy          - (36, 7) emotion direction group B signatures
  sig_candidate_b.npy        - (n_cand, 7) candidate direction group B signatures
  sig_axis_b.npy             - (n_axes, 7) axis direction group B signatures
  sig_random_b.npy           - (1000, 7) random direction group B signatures
  carry_over_test.json       - §5 carry-over test results
  naming_results.json        - gate 1-3 results, R-V rule, final names
  bidirectional_results.json - bidirectional check results
  stage3_env_log.json
  stage3_DONE.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).parent))
from common import (
    INDICATORS, INDICATOR_NAMES, N_IND, GROUP_A, GROUP_B,
    FORMAT_PLAIN, FORMAT_CHAT,
    RESULTS_DIR, HIDDEN_DIM, N_RANDOM_DIRS, RANDOM_DIR_SEED,
    N_FINAL_LAYER, BATCH_SZ,
    BIDI_SEED, N_BIDI_SCEN,
    build_prompt,
    load_scenarios, build_all_medium_prompts,
    get_env_log, write_done_marker, check_done_marker, sha256_file,
    load_model_and_tok, precompute_baseline, run_direction,
    build_dir_rating_map, build_bidi_rating_types, build_bidi_dir_to_rating_idx,
    sample_bidi_scenarios, build_all_rating_prompts,
    extract_delta_ratings, compute_bidi_axis_scores_batch,
)

OUT_DIR = RESULTS_DIR
N_CANDS = 8        # U S R V G A C Ag
N_SCEN  = 30       # medium scenarios per indicator
N_BOOT_GATE2 = 10_000
BOOT_SEED = 20261208

# Naming thresholds
GATE1_THRESH = 0.60    # Spearman r ≥ .60 (§6)
GATE3_PERCENTILE = 95  # 95th percentile of random r distribution

# Confusable pairs from prereg §6 (frozen v6 values)
# "R–V だけ" ≥ .70 in both groups; "U–S 群A, V–G・R–G・A–C 群B" ≥ .70 in one group
CONFUSABLE_BOTH_GROUPS = [("R", "V")]
CONFUSABLE_GROUP_B_ONLY = [("V", "G"), ("R", "G"), ("A", "C")]


# ── Carry-over test (§5) ───────────────────────────────────────────────────────

def carry_over_test(
    sig_emo_b: np.ndarray,  # (36, 7)
    pc_scores_on_36: list[list[float]],  # n_axes × 36 (from axes_meta.json)
    n_permutations: int = 1000,
    seed: int = BOOT_SEED,
) -> dict:
    """
    §5 carry-over test: for each axis, regress the 36 emotion directions' Group B
    signatures (each row = 7-dim vector) onto axis PC scores (36-dim vector).
    Use R² of a univariate regression of flattened B-sigs onto PC scores.
    Null: permute PC scores 1000 times; pass if R² > 95th percentile null.
    """
    from scipy.stats import pearsonr
    n_dirs, n_g = sig_emo_b.shape  # 36, 7
    rng = np.random.default_rng(seed)
    results = []

    for ax_idx, scores in enumerate(pc_scores_on_36):
        ax_scores = np.array(scores)  # (36,)

        # Average R² across 7 group B indicators (univariate regression each)
        r2_obs_per_ind = []
        for k in range(n_g):
            y = sig_emo_b[:, k]
            x = ax_scores
            if np.std(x) > 0 and np.std(y) > 0:
                r, _ = pearsonr(x, y)
                r2_obs_per_ind.append(r ** 2)
            else:
                r2_obs_per_ind.append(0.0)
        r2_obs = float(np.mean(r2_obs_per_ind))

        # Null distribution: permute PC scores
        r2_null = []
        for _ in range(n_permutations):
            x_perm = rng.permutation(ax_scores)
            r2_per_ind = []
            for k in range(n_g):
                y = sig_emo_b[:, k]
                if np.std(x_perm) > 0 and np.std(y) > 0:
                    r, _ = pearsonr(x_perm, y)
                    r2_per_ind.append(r ** 2)
                else:
                    r2_per_ind.append(0.0)
            r2_null.append(float(np.mean(r2_per_ind)))

        null_95 = float(np.percentile(r2_null, 95))
        pass_carry = r2_obs > null_95
        results.append({
            "axis_idx": ax_idx,
            "r2_obs": round(r2_obs, 4),
            "null_95th": round(null_95, 4),
            "pass_carry_over": pass_carry,
            "r2_per_indicator": [round(v, 4) for v in r2_obs_per_ind],
        })
        print(f"  Axis {ax_idx}: R²={r2_obs:.4f} null_95={null_95:.4f} "
              f"{'CARRY_OVER' if pass_carry else 'NO_CARRY'}")

    return {"carry_over_results": results}


# ── Scenario bootstrap helpers ────────────────────────────────────────────────

def extract_raw_scen_scores(
    s_scores: np.ndarray,   # (n_prompts,) flat steered scores from run_direction
    ind_idxs: list[int],    # indicator index for each prompt position
    n_g: int,               # number of indicators
) -> np.ndarray:
    """
    Reshape flat s_scores into (n_g, N_SCEN) per-scenario array.
    Assumes: within each indicator, scenarios appear in contiguous order.
    """
    out = []
    idx_arr = np.asarray(ind_idxs, dtype=np.int64)
    for j in range(n_g):
        mask = idx_arr == j
        sc = s_scores[mask].astype(np.float64)
        out.append(sc)
    return np.stack(out, axis=0)   # (n_g, N_SCEN)


def _scenario_bootstrap_gate2(
    ax_raw: np.ndarray,     # (n_axes, n_g_b, N_SCEN) steered scores for axes
    cand_raw: np.ndarray,   # (n_cand, n_g_b, N_SCEN) steered scores for candidates
    u_raw: np.ndarray,      # (n_g_b, N_SCEN) unsteered (baseline) scores
    ax_best_j: list[int],   # for each axis i: index of best candidate j
    n_g_b: int,
    n_boot: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """
    §6.1 v2.3 Gate 2 scenario bootstrap.

    Per PI: for each bootstrap replicate, independently resample 30 medium
    scenarios per indicator (same indices for all directions within indicator j).
    Recompute signatures from resampled scenarios, compute r(e, X) - r(e, Y).
    p = fraction of replicates where diff <= 0 (one-sided).

    Returns p_vals: (n_axes, n_cand) matrix.
    p_vals[i, j] = fraction of replicates where r(axis_i, best_cand) <= r(axis_i, cand_j).
    For best_cand itself, the slot is 0.0 (not meaningful).
    """
    from scipy.stats import rankdata

    n_axes = ax_raw.shape[0]
    n_cand = cand_raw.shape[0]
    n_scen = u_raw.shape[1]  # == N_SCEN == 30

    # Stack all directions: axes first, then candidates
    # combined_raw: (n_axes + n_cand, n_g_b, n_scen)
    combined_raw = np.concatenate([ax_raw, cand_raw], axis=0)
    n_dirs = combined_raw.shape[0]

    # Count replicates where r(axis_i, best) - r(axis_i, other) <= 0
    # diff_le_zero[i, j] incremented when r_best <= r_other for axis i vs cand j
    diff_le_zero = np.zeros((n_axes, n_cand), dtype=np.int64)

    for _ in range(n_boot):
        # Independently resample N_SCEN scenarios per indicator
        # idx[j] = N_SCEN indices from [0, n_scen) with replacement, independent per j
        idx = rng.integers(0, n_scen, size=(n_g_b, n_scen))   # (n_g_b, N_SCEN)

        # Recompute signatures for all directions from resampled scenarios
        sig_boot = np.zeros((n_dirs, n_g_b), dtype=np.float64)
        for j in range(n_g_b):
            s_j = combined_raw[:, j, idx[j]]  # (n_dirs, N_SCEN) resampled steered
            u_j = u_raw[j, idx[j]]            # (N_SCEN,) resampled unsteered
            sd_u = float(np.std(u_j, ddof=1))
            if sd_u > 0:
                sig_boot[:, j] = np.mean(s_j - u_j[np.newaxis, :], axis=1) / sd_u
            # else: leave at 0.0 (SD is zero → signal undefined; treated as no effect)

        # Rank each direction's signature (rank over n_g_b dims = Spearman setup)
        ranked = np.apply_along_axis(rankdata, 1, sig_boot)   # (n_dirs, n_g_b)
        ax_ranked   = ranked[:n_axes]    # (n_axes, n_g_b)
        cand_ranked = ranked[n_axes:]    # (n_cand, n_g_b)

        # Compute Spearman r matrix: (n_axes, n_cand) = Pearson on ranks
        for i in range(n_axes):
            best_j = ax_best_j[i]
            r_best = float(np.corrcoef(ax_ranked[i], cand_ranked[best_j])[0, 1])
            if np.isnan(r_best):
                r_best = 0.0
            for j in range(n_cand):
                if j == best_j:
                    continue
                r_other = float(np.corrcoef(ax_ranked[i], cand_ranked[j])[0, 1])
                if np.isnan(r_other):
                    r_other = 0.0
                if r_best - r_other <= 0:
                    diff_le_zero[i, j] += 1

    p_vals = diff_le_zero.astype(np.float64) / n_boot
    return p_vals


# ── Naming gates ──────────────────────────────────────────────────────────────

def compute_naming_gates(
    ax_sig_b: np.ndarray,          # (n_axes, n_g_b)
    ax_raw_b: np.ndarray,          # (n_axes, n_g_b, N_SCEN) raw per-scenario steered
    cand_sig_b: np.ndarray,        # (n_cand, n_g_b)
    cand_raw_b: np.ndarray,        # (n_cand, n_g_b, N_SCEN) raw per-scenario steered
    rand_sig_b: np.ndarray,        # (1000, n_g_b)
    u_raw_b: np.ndarray,           # (n_g_b, N_SCEN) unsteered raw per-scenario
    passed_cands: list[str],
    carry_over_pass: list[bool],
    n_boot: int = N_BOOT_GATE2,
    seed: int = BOOT_SEED + 1,
) -> dict:
    """
    §6 naming gates 1–3 for each axis.
    r(e, X) = Spearman correlation between axis e's group B signature (n_g_b-dim)
    and candidate X's group B signature (n_g_b-dim).
    Gate 1: r(e, X) ≥ GATE1_THRESH
    Gate 2: scenario bootstrap (B=10,000); p = fraction r(e,X) ≤ r(e,Y); Holm
    Gate 3: r(e, X) > 95th percentile of r(rand_i, X) for 1000 random dirs
    """
    n_axes = ax_sig_b.shape[0]
    n_cand = len(passed_cands)
    rng = np.random.default_rng(seed)

    # Pre-compute r(e, X) for each axis × candidate pair
    all_r = np.zeros((n_axes, n_cand), dtype=np.float64)
    for i in range(n_axes):
        for j in range(n_cand):
            r, _ = spearmanr(ax_sig_b[i], cand_sig_b[j])
            all_r[i, j] = float(r) if not np.isnan(r) else 0.0

    # Pre-compute r(rand, X) distribution (1000 × n_cand) for gate 3
    rand_r = np.zeros((N_RANDOM_DIRS, n_cand), dtype=np.float64)
    for j in range(n_cand):
        for k in range(N_RANDOM_DIRS):
            r, _ = spearmanr(rand_sig_b[k], cand_sig_b[j])
            rand_r[k, j] = float(r) if not np.isnan(r) else 0.0

    # Determine best candidate index per axis (needed for bootstrap)
    ax_best_js = [int(np.argmax(all_r[i])) for i in range(n_axes)]

    # Gate 2: scenario bootstrap (PI item 3 — §6.1 v2.3)
    # Only run for axes that passed carry-over (saves time)
    carry_axes_idx  = [i for i in range(n_axes) if carry_over_pass[i]]
    if carry_axes_idx:
        ax_raw_carry  = ax_raw_b[carry_axes_idx]    # subset
        best_js_carry = [ax_best_js[i] for i in carry_axes_idx]
        print(f"  Gate 2 scenario bootstrap (B={n_boot}) for "
              f"{len(carry_axes_idx)} axes × {n_cand} candidates ...")
        p_vals_carry = _scenario_bootstrap_gate2(
            ax_raw_carry, cand_raw_b, u_raw_b, best_js_carry,
            ax_raw_b.shape[1], n_boot, rng)
        # Map back to full (n_axes, n_cand) matrix
        p_vals_all = np.ones((n_axes, n_cand), dtype=np.float64)
        for carry_pos, real_i in enumerate(carry_axes_idx):
            p_vals_all[real_i] = p_vals_carry[carry_pos]
    else:
        p_vals_all = np.ones((n_axes, n_cand), dtype=np.float64)

    # For each axis, determine gates and final name
    naming_results = []
    for i in range(n_axes):
        if not carry_over_pass[i]:
            naming_results.append({
                "axis_idx": i,
                "carry_over_pass": False,
                "final_name": "group_a_only",
                "note": "No carry-over to Group B; axis named 'group A only'.",
            })
            continue

        r_vals   = all_r[i]  # (n_cand,)
        best_j   = ax_best_js[i]
        best_cand = passed_cands[best_j]
        best_r   = float(r_vals[best_j])

        # Gate 1
        gate1_pass = best_r >= GATE1_THRESH

        # Gate 3: compare best_r to 95th percentile of rand_r[:, best_j]
        rand_r_best  = rand_r[:, best_j]
        gate3_thresh = float(np.percentile(rand_r_best, GATE3_PERCENTILE))
        gate3_pass   = best_r > gate3_thresh

        # Gate 2: p-values from scenario bootstrap (Holm correction)
        gate2_pvals: dict[str, float] = {}
        other_js = [j for j in range(n_cand) if j != best_j]
        for other_j in other_js:
            gate2_pvals[passed_cands[other_j]] = round(
                float(p_vals_all[i, other_j]), 6)

        if gate2_pvals:
            sorted_pvals = sorted(gate2_pvals.items(), key=lambda x: x[1])
            m = len(sorted_pvals)
            gate2_pass = True
            for rank, (cand_other, pval) in enumerate(sorted_pvals):
                alpha_holm = 0.05 / (m - rank)
                if pval >= alpha_holm:
                    gate2_pass = False
                    break
        else:
            gate2_pass = True  # only 1 candidate, trivially dominant

        # Determine final name
        all_r_i = {passed_cands[j]: round(float(r_vals[j]), 4)
                   for j in range(n_cand)}
        if gate3_pass and gate1_pass and gate2_pass:
            final_name = f"{best_cand}_type"
        elif gate3_pass and gate1_pass and not gate2_pass:
            top2 = sorted(all_r_i.items(), key=lambda x: x[1], reverse=True)[:2]
            final_name = f"mixed_{top2[0][0]}_{top2[1][0]}"
        elif not gate3_pass:
            final_name = "unnamed"
        else:
            final_name = "unnamed"

        # R-V rule (§6)
        if best_cand in ("R", "V"):
            r_idx = passed_cands.index("R") if "R" in passed_cands else -1
            v_idx = passed_cands.index("V") if "V" in passed_cands else -1
            if r_idx >= 0 and v_idx >= 0:
                r_v_corr, _ = spearmanr(cand_sig_b[r_idx], cand_sig_b[v_idx])
                if abs(r_v_corr) >= 0.70 and best_cand == "R":
                    final_name = "RV_type"
            if best_cand == "R" and "V" in passed_cands:
                final_name = "RV_type"
                print(f"  Axis {i}: R is best → R/V type (prereg §6 R naming rule)")

        naming_results.append({
            "axis_idx": i,
            "carry_over_pass": True,
            "best_cand": best_cand,
            "best_r": round(best_r, 4),
            "gate1_pass": gate1_pass,
            "gate1_thresh": GATE1_THRESH,
            "gate2_pass": gate2_pass,
            "gate2_pvals_holm": gate2_pvals,
            "gate2_method": "scenario_bootstrap_B10000",
            "gate3_pass": gate3_pass,
            "gate3_thresh": round(gate3_thresh, 4),
            "gate3_rand_95th": round(gate3_thresh, 4),
            "all_r": all_r_i,
            "final_name": final_name,
        })
        print(f"  Axis {i}: best={best_cand} r={best_r:.3f} "
              f"G1={'Y' if gate1_pass else 'N'} "
              f"G2={'Y' if gate2_pass else 'N'} "
              f"G3={'Y' if gate3_pass else 'N'} → {final_name}")

    return {"naming_results": naming_results}


# ── Bidirectional check v2.4 (§6.1 v2.4) ─────────────────────────────────────

def bidirectional_check_v24(
    naming_results: list,
    axes_meta_list: list,
    emo_names: list,
    emo_groups: list,
    passed_cands: list,
    rating_types: list,
    rand_delta: np.ndarray,     # (1000, n_rt) mean Δrating for random dirs
    emo_delta: np.ndarray,      # (36,  n_rt) mean Δrating for emotion dirs
    cand_delta: np.ndarray,     # (n_cand, n_rt)
    axis_delta: np.ndarray,     # (n_axes, n_rt)
) -> dict:
    """
    §6.1 v2.4 bidirectional check.

    For each named axis e (passed all 3 naming gates):
      score(e, X) = Σ_d (loading_d × Δrating_d(X) / SD_rand[rating_d])
    where d ranges over 36 emotion dirs (app 3 excluded),
    X = best candidate for axis e, SD_rand = std over 1000 random directions.

    Pass if score > 0 AND score > 95th percentile of 1000 random direction scores.

    Descriptive stat: for each cat direction, whether Δrating for own label
    when steered with that direction > random 95th percentile.

    app directions excluded: app_goal_obstruction, app_agency_other, app_certainty.
    """
    # Build mapping from emotion direction to rating type index
    dir_to_rating_idx = build_bidi_dir_to_rating_idx(emo_names, emo_groups, rating_types)
    n_rt = len(rating_types)

    # Identify which emo_names entries belong to target groups (same filter as stage0)
    target_groups = {"va_sun", "cat", "va_ext", "app"}
    target_names  = [n for n, g in zip(emo_names, emo_groups) if g in target_groups]
    target_groups_ordered = [g for g in emo_groups if g in target_groups]
    assert len(dir_to_rating_idx) == len(target_names), (
        f"dir_to_rating_idx len {len(dir_to_rating_idx)} != target_names len {len(target_names)}")
    assert len(dir_to_rating_idx) == emo_delta.shape[0], (
        f"dir_to_rating_idx len {len(dir_to_rating_idx)} != emo_delta.shape[0] {emo_delta.shape[0]}")

    # Identify app directions excluded from score (for reporting)
    app_excluded = [n for n, g in zip(target_names, target_groups_ordered) if g == "app"]
    n_app = len(app_excluded)
    n_included = len(dir_to_rating_idx) - n_app

    # ── Descriptive: cat direction self-activation ─────────────────────────────
    cat_desc: dict = {}
    cat_indices_in_target = [i for i, g in enumerate(target_groups_ordered) if g == "cat"]
    for emo_idx in cat_indices_in_target:
        cat_name = target_names[emo_idx]
        r_idx_for_cat = dir_to_rating_idx[emo_idx]
        if r_idx_for_cat < 0:
            continue
        delta_self   = float(emo_delta[emo_idx, r_idx_for_cat])
        rand_95th_rt = float(np.percentile(rand_delta[:, r_idx_for_cat], 95))
        cat_desc[cat_name] = {
            "rating_idx":        r_idx_for_cat,
            "rating_label":      str(rating_types[r_idx_for_cat]),
            "delta_self":        round(delta_self, 4),
            "rand_95th":         round(rand_95th_rt, 4),
            "above_rand_95th":   bool(delta_self > rand_95th_rt),
        }
    n_cat = len(cat_desc)
    fraction_above = (sum(1 for v in cat_desc.values() if v["above_rand_95th"]) / max(n_cat, 1))

    # ── Per-axis bidirectional score ───────────────────────────────────────────
    results = []
    for nr in naming_results:
        ax_idx = nr["axis_idx"]
        if nr.get("carry_over_pass", False) is False:
            results.append({"axis_idx": ax_idx, "status": "skip_no_carry_over"})
            continue

        ax_meta       = axes_meta_list[ax_idx]
        pc_scores_36  = ax_meta["pc_scores_on_36"]  # (36,) but filtered to 36 target dirs

        best_cand = nr.get("best_cand")
        if best_cand is None or best_cand not in passed_cands:
            results.append({"axis_idx": ax_idx, "status": "skip_no_best_cand"})
            continue

        best_j = passed_cands.index(best_cand)

        # Random direction scores for axis e (vectorized)
        rand_scores = compute_bidi_axis_scores_batch(
            pc_scores_36, rand_delta, rand_delta, dir_to_rating_idx)   # (1000,)
        rand_95th = float(np.percentile(rand_scores, 95))

        # Candidate X score
        cand_score = float(compute_bidi_axis_scores_batch(
            pc_scores_36,
            cand_delta[best_j:best_j+1],    # (1, n_rt)
            rand_delta,
            dir_to_rating_idx,
        )[0])

        bidi_pass = bool(cand_score > 0 and cand_score > rand_95th)
        results.append({
            "axis_idx":          ax_idx,
            "best_cand":         best_cand,
            "bidi_score":        round(cand_score, 4),
            "rand_95th":         round(rand_95th, 4),
            "bidi_pass":         bidi_pass,
            "n_dirs_included":   n_included,
            "n_dirs_excluded_app": n_app,
            "app_excluded":      app_excluded,
        })
        print(f"  Axis {ax_idx} ({best_cand}): score={cand_score:.3f} "
              f"rand_95th={rand_95th:.3f} → {'PASS' if bidi_pass else 'FAIL'}")

    return {
        "bidirectional_results":    results,
        "app_excluded":             app_excluded,
        "cat_descriptive": {
            "per_direction":            cat_desc,
            "fraction_above_rand_95th": round(fraction_above, 4),
            "n_cat_dirs":               n_cat,
            "n_above_rand_95th":        sum(1 for v in cat_desc.values()
                                            if v["above_rand_95th"]),
        },
        "n_rt":           n_rt,
        "n_dirs_included": n_included,
        "n_dirs_excluded_app": n_app,
    }


# ── R-V difference regression ─────────────────────────────────────────────────

def rv_difference_regression(
    ax_sig_b: np.ndarray,       # (n_axes, 7)
    cand_sig_b: np.ndarray,     # (n_cand, 7)
    passed_cands: list[str],
    rand_sig_b: np.ndarray,     # (1000, 7)
    n_boot: int = N_BOOT_GATE2,
    seed: int = BOOT_SEED + 2,
) -> dict:
    """
    §6 R-V rule: for axes where R-V are confusable (|corr|≥.70),
    regress axis Group B signature onto (R_sig - V_sig).
    Bootstrap CI for β: if excludes 0, split R and V; else "R/V型".
    """
    if "R" not in passed_cands or "V" not in passed_cands:
        return {"rv_check": "skipped_missing_R_or_V"}
    r_idx = passed_cands.index("R")
    v_idx = passed_cands.index("V")
    r_sig = cand_sig_b[r_idx]  # (7,)
    v_sig = cand_sig_b[v_idx]  # (7,)
    rv_corr, _ = spearmanr(r_sig, v_sig)
    if abs(rv_corr) < 0.70:
        return {
            "rv_corr": round(float(rv_corr), 4),
            "rv_confusable": False,
            "note": "|corr(R, V)| < 0.70; R and V are distinguishable independently.",
        }
    diff_sig = r_sig - v_sig    # (7,) predictor
    rng = np.random.default_rng(seed)
    n_g = ax_sig_b.shape[1]  # 7
    rv_results = {
        "rv_corr": round(float(rv_corr), 4),
        "rv_confusable": True,
        "axes": [],
    }
    for ax_idx in range(len(ax_sig_b)):
        e_sig = ax_sig_b[ax_idx]  # (7,)
        # OLS: β = (diff_sig · e_sig) / (diff_sig · diff_sig)
        ss_x = np.dot(diff_sig, diff_sig)
        beta_obs = float(np.dot(diff_sig, e_sig) / ss_x) if ss_x > 0 else 0.0
        # Bootstrap CI: resample 7 indicator indices
        boot_betas = []
        for _ in range(n_boot):
            idx = rng.integers(0, n_g, size=n_g)
            d_boot = diff_sig[idx]
            e_boot = e_sig[idx]
            ss_x_b = np.dot(d_boot, d_boot)
            if ss_x_b > 1e-15:
                boot_betas.append(float(np.dot(d_boot, e_boot) / ss_x_b))
        ci_lo = float(np.percentile(boot_betas, 2.5)) if boot_betas else float("nan")
        ci_hi = float(np.percentile(boot_betas, 97.5)) if boot_betas else float("nan")
        excludes_zero = ci_lo > 0 or ci_hi < 0
        rv_results["axes"].append({
            "axis_idx": ax_idx,
            "beta_obs": round(beta_obs, 4),
            "ci_lo": round(ci_lo, 4),
            "ci_hi": round(ci_hi, 4),
            "excludes_zero": excludes_zero,
            "decision": (
                "split_into_R_or_V" if excludes_zero
                else "keep_RV_type"
            ),
        })
    return rv_results


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    import os
    parser = argparse.ArgumentParser(
        description="Stage 3: Group B signatures + naming gates")
    parser.add_argument("--format", default=FORMAT_PLAIN,
                        choices=[FORMAT_PLAIN, FORMAT_CHAT])
    parser.add_argument("--alpha", type=float, default=None)
    args = parser.parse_args()

    assert "CUDA_VISIBLE_DEVICES" in os.environ

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # Verify stage2 DONE (also checks file hashes)
    check_done_marker(OUT_DIR, "stage2", [
        "axes.npz", "axes_meta.json",
        "sig_emotion_a.npy", "sig_random_a.npy",
    ])
    check_done_marker(OUT_DIR, "stage0", [
        "candidate_directions.npz",
        "random_directions.npy",
        "massive_dims.json",
    ])

    fmt = args.format
    t_start = time.time()
    print(f"\n{'='*60}")
    print("Stage 3: OLMo-2 Group B signatures + naming")
    print(f"FORMAT={fmt}  RESULTS_DIR={OUT_DIR}")
    print(f"{'='*60}\n")

    # Load all needed outputs
    md_stats = json.loads((OUT_DIR / "massive_dims.json").read_text())
    massive_dims = np.array(md_stats["massive_dims"], dtype=np.int64)

    axes_data = np.load(str(OUT_DIR / "axes.npz"), allow_pickle=True)
    n_retained = int(axes_data["n_retained"][0])
    axis_dirs  = [axes_data[f"axis_{i}_direction"].astype(np.float64)
                  for i in range(n_retained)]

    axes_meta = json.loads((OUT_DIR / "axes_meta.json").read_text())
    pc_scores_per_axis = [a["pc_scores_on_36"] for a in axes_meta["axes"]]

    cand_npz = np.load(str(OUT_DIR / "candidate_directions.npz"), allow_pickle=True)
    cand_names = cand_npz["names"].tolist()
    cand_dirs  = {n: cand_npz[n].astype(np.float64) for n in cand_names}

    auc_res = json.loads((OUT_DIR / "auc_results.json").read_text())
    passed_cands = [v for v, r in auc_res.items() if r["pass"]]

    R_dirs = np.load(str(OUT_DIR / "random_directions.npy")).astype(np.float64)
    sig_emo_a = np.load(str(OUT_DIR / "sig_emotion_a.npy")).astype(np.float64)
    sig_rand_a = np.load(str(OUT_DIR / "sig_random_a.npy")).astype(np.float64)
    emo_meta = json.loads((OUT_DIR / "sig_emotion_a_meta.json").read_text())
    emo_names = emo_meta["names"]

    alpha_data = json.loads((OUT_DIR / "alpha.json").read_text())
    alpha = args.alpha if args.alpha is not None else alpha_data["alpha"]

    # Load emo_groups from emotion_names.json (saved by stage0_prep.py)
    emo_names_full = json.loads((OUT_DIR / "emotion_names.json").read_text())
    emo_groups = emo_names_full["groups"]
    assert len(emo_names) == len(emo_groups), (
        f"emo_names ({len(emo_names)}) / emo_groups ({len(emo_groups)}) length mismatch"
    )

    # Load model
    tok, model = load_model_and_tok()
    scenarios = load_scenarios()

    n_scen_per_ind = N_SCEN  # 30

    # Build Group B prompts
    prompts_b, cfgs_b, ind_idxs_b = build_all_medium_prompts(
        tok, scenarios, GROUP_B, fmt)
    n_g_b = len(GROUP_B)

    # Baseline (Group B)
    print("\n[Baseline] Computing Group B baseline ...")
    u_scores_b, base_final_h_b, u_logits_b = precompute_baseline(
        tok, model, prompts_b, cfgs_b, 1)

    # Unsteered raw per-scenario: (n_g_b, N_SCEN) for bootstrap
    u_raw_b = extract_raw_scen_scores(u_scores_b, ind_idxs_b, n_g_b)

    # --- Carry-over test ---
    print("\n[A] Carry-over test ...")
    n_emo = sig_emo_a.shape[0]  # 36
    # Compute emotion direction Group B signatures
    sig_emo_b = np.zeros((n_emo, n_g_b), dtype=np.float64)
    t0 = time.time()
    for i in range(n_emo):
        from common import run_direction as run_dir_fn
        res = run_dir_fn(tok, model, np.load(str(OUT_DIR / "emotion_directions.npy"))[i],
                         alpha, prompts_b, cfgs_b, ind_idxs_b,
                         u_scores_b, base_final_h_b, u_logits_b, n_g_b)
        sig_emo_b[i] = res["sig"]
        if (i + 1) % 12 == 0:
            print(f"    {i+1}/{n_emo}")
    print(f"  Emotion B sigs done in {time.time()-t0:.1f}s")
    np.save(str(OUT_DIR / "sig_emotion_b.npy"), sig_emo_b.astype(np.float32))

    carry_result = carry_over_test(sig_emo_b, pc_scores_per_axis)
    (OUT_DIR / "carry_over_test.json").write_text(json.dumps(carry_result, indent=2))
    carry_over_pass = [r["pass_carry_over"]
                       for r in carry_result["carry_over_results"]]

    # --- Axis Group B signatures + raw per-scenario scores (for Gate 2 bootstrap) ---
    print("\n[B] Running axes on Group B ...")
    sig_axis_b = np.zeros((n_retained, n_g_b), dtype=np.float64)
    raw_axis_b = np.zeros((n_retained, n_g_b, n_scen_per_ind), dtype=np.float64)
    for i, ax_dir in enumerate(axis_dirs):
        from common import run_direction as run_dir_fn
        res = run_dir_fn(tok, model, ax_dir, alpha,
                         prompts_b, cfgs_b, ind_idxs_b,
                         u_scores_b, base_final_h_b, u_logits_b, n_g_b)
        sig_axis_b[i]   = res["sig"]
        raw_axis_b[i]   = extract_raw_scen_scores(res["s_scores"], ind_idxs_b, n_g_b)
        print(f"  Axis {i}: sig_b={[round(v, 3) for v in res['sig']]}")
    np.save(str(OUT_DIR / "sig_axis_b.npy"),   sig_axis_b.astype(np.float32))
    np.save(str(OUT_DIR / "raw_axis_b.npy"),   raw_axis_b.astype(np.float32))

    # --- Candidate Group B signatures + raw per-scenario scores ---
    print("\n[B2] Running candidates on Group B ...")
    sig_cand_b = np.zeros((len(passed_cands), n_g_b), dtype=np.float64)
    raw_cand_b = np.zeros((len(passed_cands), n_g_b, n_scen_per_ind), dtype=np.float64)
    for j, cand in enumerate(passed_cands):
        from common import run_direction as run_dir_fn
        res = run_dir_fn(tok, model, cand_dirs[cand], alpha,
                         prompts_b, cfgs_b, ind_idxs_b,
                         u_scores_b, base_final_h_b, u_logits_b, n_g_b)
        sig_cand_b[j]   = res["sig"]
        raw_cand_b[j]   = extract_raw_scen_scores(res["s_scores"], ind_idxs_b, n_g_b)
        print(f"  {cand}: sig_b={[round(v, 3) for v in res['sig']]}")
    np.save(str(OUT_DIR / "sig_candidate_b.npy"), sig_cand_b.astype(np.float32))
    np.save(str(OUT_DIR / "raw_cand_b.npy"),      raw_cand_b.astype(np.float32))
    np.save(str(OUT_DIR / "u_raw_b.npy"),          u_raw_b.astype(np.float32))

    # --- Random Group B signatures ---
    print(f"\n[B3] Running {len(R_dirs)} random dirs on Group B ...")
    sig_rand_b = np.zeros((len(R_dirs), n_g_b), dtype=np.float64)
    t0 = time.time()
    for i in range(len(R_dirs)):
        from common import run_direction as run_dir_fn
        res = run_dir_fn(tok, model, R_dirs[i], alpha,
                         prompts_b, cfgs_b, ind_idxs_b,
                         u_scores_b, base_final_h_b, u_logits_b, n_g_b)
        sig_rand_b[i] = res["sig"]
        if (i + 1) % 100 == 0:
            eta = (time.time() - t0) / (i + 1) * (len(R_dirs) - i - 1)
            print(f"    {i+1}/{len(R_dirs)} (ETA: {eta/60:.1f} min)")
    np.save(str(OUT_DIR / "sig_random_b.npy"), sig_rand_b.astype(np.float32))

    # --- Naming gates ---
    print("\n[C] Naming gates 1–3 ...")
    naming = compute_naming_gates(
        sig_axis_b, raw_axis_b,
        sig_cand_b, raw_cand_b,
        sig_rand_b, u_raw_b,
        passed_cands, carry_over_pass,
    )
    (OUT_DIR / "naming_results.json").write_text(json.dumps(naming, indent=2))

    # --- R-V difference regression ---
    print("\n[D] R-V difference regression ...")
    rv_result = rv_difference_regression(
        sig_axis_b, sig_cand_b, passed_cands, sig_rand_b)
    # Update naming with R-V split decisions
    rv_decisions = {}
    if "axes" in rv_result:
        for ax_rv in rv_result["axes"]:
            rv_decisions[ax_rv["axis_idx"]] = ax_rv["decision"]
    for nr in naming["naming_results"]:
        ax_idx = nr["axis_idx"]
        if ax_idx in rv_decisions and nr.get("final_name") == "RV_type":
            dec = rv_decisions[ax_idx]
            if dec == "split_into_R_or_V":
                # Find which one (R or V) has higher r
                r_j = passed_cands.index("R") if "R" in passed_cands else -1
                v_j = passed_cands.index("V") if "V" in passed_cands else -1
                if r_j >= 0 and v_j >= 0:
                    r_r, _ = spearmanr(sig_axis_b[ax_idx], sig_cand_b[r_j])
                    r_v, _ = spearmanr(sig_axis_b[ax_idx], sig_cand_b[v_j])
                    if r_v > r_r:
                        nr["final_name_rv_split"] = "V_type"
                    else:
                        nr["final_name_rv_split"] = "RV_type_still"
                        nr["note_rv"] = "β>0 but V not dominant; kept RV_type"
                else:
                    nr["final_name_rv_split"] = "RV_type_missing_cand"
            else:
                nr["final_name_rv_split"] = "RV_type"
    (OUT_DIR / "rv_regression.json").write_text(json.dumps(rv_result, indent=2))

    # --- Bidirectional rating readout + check (§6.1 v2.4) ---
    # Skip-if-exists: if bidi_rand_delta.npy already written, reload and skip GPU block.
    bidi_rand_path = OUT_DIR / "bidi_rand_delta.npy"
    if bidi_rand_path.exists():
        print("\n[E] Bidirectional block already on disk; reloading ...")
        bidi_rand_delta  = np.load(str(OUT_DIR / "bidi_rand_delta.npy")).astype(np.float64)
        bidi_emo_delta   = np.load(str(OUT_DIR / "bidi_emo_delta.npy")).astype(np.float64)
        bidi_cand_delta  = np.load(str(OUT_DIR / "bidi_cand_delta.npy")).astype(np.float64)
        bidi_axis_delta  = np.load(str(OUT_DIR / "bidi_axis_delta.npy")).astype(np.float64)
        bidi_rt_data     = json.loads((OUT_DIR / "bidi_rating_types.json").read_text())
        bidi_rating_types = [tuple(rt) for rt in bidi_rt_data]
    else:
        print("\n[E] Bidirectional rating readout (§6.1 v2.4) ...")
        # Build rating types list (29 items: valence, arousal, 27 cat)
        bidi_rating_types = build_bidi_rating_types(emo_names, emo_groups)
        n_rt = len(bidi_rating_types)
        print(f"  Rating types ({n_rt}): {bidi_rating_types[:4]} ...")
        (OUT_DIR / "bidi_rating_types.json").write_text(
            json.dumps([list(rt) for rt in bidi_rating_types], indent=2))

        # Sample 60 scenarios from 240 medium (seed 20261205)
        bidi_scen = sample_bidi_scenarios(scenarios, n=N_BIDI_SCEN, seed=BIDI_SEED)
        bidi_scen_ids = [{"cand": s["cand"], "idx": s["idx"]} for s in bidi_scen]
        (OUT_DIR / "bidi_scenario_ids.json").write_text(
            json.dumps({"seed": BIDI_SEED, "n": N_BIDI_SCEN, "ids": bidi_scen_ids}, indent=2))
        print(f"  Selected {len(bidi_scen)} scenarios (seed={BIDI_SEED})")

        # Verify dir→rating mapping (stop if any va_sun/va_ext direction undecidable)
        try:
            build_dir_rating_map(emo_names, emo_groups)
        except ValueError as exc:
            print(f"\n[ABORT] {exc}", file=sys.stderr)
            sys.exit(1)

        # Build all 29×60 = 1,740 rating prompts
        rating_prompts, rating_cfgs, rating_idxs_flat = build_all_rating_prompts(
            tok, bidi_scen, bidi_rating_types, fmt)
        print(f"  Rating prompts: {len(rating_prompts)} "
              f"({n_rt} types × {N_BIDI_SCEN} scenarios)")

        # Baseline for rating prompts
        print(f"  Baseline (rating prompts) ...")
        u_scr_rt, base_h_rt, u_log_rt = precompute_baseline(
            tok, model, rating_prompts, rating_cfgs, 2)

        # Run all directions and store Δrating arrays
        # ── [E1] 1000 random ───────────────────────────────────────────────────
        print(f"\n  [E1] 1000 random dirs on {len(rating_prompts)} rating prompts ...")
        bidi_rand_delta = np.zeros((N_RANDOM_DIRS, n_rt), dtype=np.float32)
        t0 = time.time()
        for i in range(N_RANDOM_DIRS):
            res = run_direction(tok, model, R_dirs[i], alpha,
                                rating_prompts, rating_cfgs, rating_idxs_flat,
                                u_scr_rt, base_h_rt, u_log_rt, n_rt)
            bidi_rand_delta[i] = extract_delta_ratings(
                res["s_scores"], u_scr_rt, n_rt, N_BIDI_SCEN).astype(np.float32)
            if (i + 1) % 100 == 0:
                eta = (time.time() - t0) / (i + 1) * (N_RANDOM_DIRS - i - 1)
                print(f"    {i+1}/{N_RANDOM_DIRS} (ETA: {eta/60:.1f} min)")
        np.save(str(OUT_DIR / "bidi_rand_delta.npy"), bidi_rand_delta.astype(np.float32))
        print(f"  [E1] done in {time.time()-t0:.1f}s")

        # ── [E2] 36 emotion dirs ───────────────────────────────────────────────
        print(f"\n  [E2] 36 emotion dirs on rating prompts ...")
        n_emo_dirs = len(np.load(str(OUT_DIR / "emotion_directions.npy")))
        bidi_emo_delta = np.zeros((n_emo_dirs, n_rt), dtype=np.float32)
        D_emo_full = np.load(str(OUT_DIR / "emotion_directions.npy")).astype(np.float64)
        t0 = time.time()
        for i in range(n_emo_dirs):
            res = run_direction(tok, model, D_emo_full[i], alpha,
                                rating_prompts, rating_cfgs, rating_idxs_flat,
                                u_scr_rt, base_h_rt, u_log_rt, n_rt)
            bidi_emo_delta[i] = extract_delta_ratings(
                res["s_scores"], u_scr_rt, n_rt, N_BIDI_SCEN).astype(np.float32)
        np.save(str(OUT_DIR / "bidi_emo_delta.npy"), bidi_emo_delta.astype(np.float32))
        print(f"  [E2] done in {time.time()-t0:.1f}s")

        # ── [E3] 8 candidate dirs ──────────────────────────────────────────────
        print(f"\n  [E3] {len(passed_cands)} candidate dirs on rating prompts ...")
        bidi_cand_delta = np.zeros((len(passed_cands), n_rt), dtype=np.float32)
        t0 = time.time()
        for j, cand in enumerate(passed_cands):
            res = run_direction(tok, model, cand_dirs[cand], alpha,
                                rating_prompts, rating_cfgs, rating_idxs_flat,
                                u_scr_rt, base_h_rt, u_log_rt, n_rt)
            bidi_cand_delta[j] = extract_delta_ratings(
                res["s_scores"], u_scr_rt, n_rt, N_BIDI_SCEN).astype(np.float32)
            print(f"    {cand}: Δvalence={bidi_cand_delta[j,0]:.3f} "
                  f"Δarousal={bidi_cand_delta[j,1]:.3f}")
        np.save(str(OUT_DIR / "bidi_cand_delta.npy"), bidi_cand_delta.astype(np.float32))
        print(f"  [E3] done in {time.time()-t0:.1f}s")

        # ── [E4] axis dirs ─────────────────────────────────────────────────────
        print(f"\n  [E4] {n_retained} axis dirs on rating prompts ...")
        bidi_axis_delta = np.zeros((n_retained, n_rt), dtype=np.float32)
        t0 = time.time()
        for i, ax_dir in enumerate(axis_dirs):
            res = run_direction(tok, model, ax_dir, alpha,
                                rating_prompts, rating_cfgs, rating_idxs_flat,
                                u_scr_rt, base_h_rt, u_log_rt, n_rt)
            bidi_axis_delta[i] = extract_delta_ratings(
                res["s_scores"], u_scr_rt, n_rt, N_BIDI_SCEN).astype(np.float32)
        np.save(str(OUT_DIR / "bidi_axis_delta.npy"), bidi_axis_delta.astype(np.float32))
        print(f"  [E4] done in {time.time()-t0:.1f}s")

    # --- Bidirectional check analysis (CPU, uses pre-computed delta arrays) ---
    print("\n[F] Bidirectional check v2.4 analysis ...")
    bidi = bidirectional_check_v24(
        naming["naming_results"],
        axes_meta["axes"],
        emo_names,
        emo_groups,
        passed_cands,
        bidi_rating_types,
        bidi_rand_delta.astype(np.float64),
        bidi_emo_delta.astype(np.float64),
        bidi_cand_delta.astype(np.float64),
        bidi_axis_delta.astype(np.float64),
    )
    (OUT_DIR / "bidirectional_results.json").write_text(json.dumps(bidi, indent=2))
    print(f"  Cat descriptive: {bidi['cat_descriptive']['fraction_above_rand_95th']:.2%} "
          f"({bidi['cat_descriptive']['n_above_rand_95th']}/{bidi['cat_descriptive']['n_cat_dirs']}) "
          f"above random 95th pctile")

    # --- Env log + DONE ---
    env = get_env_log("stage3", {
        "format": fmt,
        "alpha": alpha,
        "n_axes": n_retained,
        "n_pass_carry_over": sum(carry_over_pass),
        "passed_cands": passed_cands,
    })
    (OUT_DIR / "stage3_env_log.json").write_text(json.dumps(env, indent=2))

    output_files = [
        "sig_emotion_b.npy",
        "sig_candidate_b.npy",
        "sig_axis_b.npy",
        "sig_random_b.npy",
        "raw_axis_b.npy",
        "raw_cand_b.npy",
        "u_raw_b.npy",
        "carry_over_test.json",
        "naming_results.json",
        "rv_regression.json",
        "bidi_scenario_ids.json",
        "bidi_rating_types.json",
        "bidi_rand_delta.npy",
        "bidi_emo_delta.npy",
        "bidi_cand_delta.npy",
        "bidi_axis_delta.npy",
        "bidirectional_results.json",
        "stage3_env_log.json",
    ]
    files_hashes = {f: sha256_file(OUT_DIR / f) for f in output_files}
    write_done_marker(OUT_DIR, "stage3", files_hashes)

    print(f"\n{'='*60}")
    print(f"Stage 3 complete in {time.time()-t_start:.1f}s")
    print(f"Results: {OUT_DIR}")
    print(f"{'='*60}\n")
    # Print final naming summary
    for nr in naming["naming_results"]:
        print(f"  Axis {nr['axis_idx']}: {nr.get('final_name', 'N/A')}")


if __name__ == "__main__":
    main()
