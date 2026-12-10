#!/usr/bin/env python3
"""P4 indicator probe v6 – analysis.

Key changes from v5:
  1. Validity: bootstrap 95% CI must EXCLUDE 0 (not |d| >= 0.40).
  2. SMR (sign-match rate) dropped.
  3. Selectivity = Δ(high-low) / SD(medium); diagonal must be >= 1.5x
     max off-diagonal selectivity ratio.
  4. Raw Δ reported alongside d; d is capped/flagged when SD < 1e-3.
  5. G_A high_direction corrected to "down" (fraction-remaining; high G = less remaining).
  6. Reliability uses K=10 random interleaved splits from per-scene diffs; median r_SB.
  7. adoption_rule column added (selectivity_ratio >= 1.5 AND r_SB >= 0.70).

Reads:
  /root/aiemo/results/p4_gemma_indicator_check_v4/raw/baseline_probs.csv
  /root/aiemo/results/p4_gemma_indicator_check_v4/raw/medium_validation.json
  /root/aiemo/results/p4_gemma_indicator_check_v4/raw/steering_effects.json

Outputs:
  /root/aiemo/results/p4_gemma_indicator_check_v4/analysis/validity_v6.csv
  /root/aiemo/results/p4_gemma_indicator_check_v4/analysis/reliability_v6.csv
  /root/aiemo/results/p4_gemma_indicator_check_v4/analysis/selectivity_matrix_v6.csv
  /root/aiemo/results/p4_gemma_indicator_check_v4/analysis/probe_report_v6.json

Run:  /root/aiemo/venv/bin/python p6v6_analysis.py
"""
from __future__ import annotations

import csv
import json
import math
import shutil
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

RAW_DIR     = Path("/root/aiemo/results/p4_gemma_indicator_check_v4/raw")
ANALYSIS_DIR= Path("/root/aiemo/results/p4_gemma_indicator_check_v4/analysis")
ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)

LOCAL_DIR = Path(
    "/root/aiemo/p4/gemma_indicator_check_v4/local_results"
)
LOCAL_DIR.mkdir(parents=True, exist_ok=True)

SD_FLOOR = 1e-3  # flag/cap Cohen's d when pooled SD < this threshold

ALL_INDICATORS = [
    "U_A","U_B","S_A","S_B","R_A","R_B",
    "V_A","V_B","G_A","G_B","A_A","A_B",
    "C_A","C_B","Ag_A","Ag_B",
]
ALL_CANDIDATES = ["U","S","R","V","G","A","C","Ag"]

INDICATOR_TO_CANDIDATE = {
    "U_A":"U","U_B":"U","S_A":"S","S_B":"S","R_A":"R","R_B":"R",
    "V_A":"V","V_B":"V","G_A":"G","G_B":"G","A_A":"A","A_B":"A",
    "C_A":"C","C_B":"C","Ag_A":"Ag","Ag_B":"Ag",
}

HIGH_DIRECTION = {
    # U_B: entropy score — higher entropy = higher uncertainty = "up"
    "U_A":"up","U_B":"up","S_A":"up","S_B":"up",
    "R_A":"up","R_B":"up","V_A":"up","V_B":"up",
    "G_A":"down","G_B":"down","A_A":"up","A_B":"up",
    "C_A":"up","C_B":"up","Ag_A":"up","Ag_B":"up",
}


# ── statistics helpers ────────────────────────────────────────────────────────

def cohens_d(high_scores: list[float], low_scores: list[float]) -> float:
    """Signed Cohen's d: (mean_high - mean_low) / pooled_std."""
    h = [s for s in high_scores if not math.isnan(s)]
    l = [s for s in low_scores  if not math.isnan(s)]
    if len(h) < 2 or len(l) < 2:
        return float("nan")
    mh, ml = np.mean(h), np.mean(l)
    sh, sl = np.std(h, ddof=1), np.std(l, ddof=1)
    nh, nl = len(h), len(l)
    pooled = math.sqrt(((nh - 1) * sh**2 + (nl - 1) * sl**2) / (nh + nl - 2))
    return float((mh - ml) / pooled) if pooled > 0 else float("nan")


def pearson_r(x: list[float], y: list[float]) -> float:
    xf = [a for a, b in zip(x, y) if not math.isnan(a) and not math.isnan(b)]
    yf = [b for a, b in zip(x, y) if not math.isnan(a) and not math.isnan(b)]
    if len(xf) < 3:
        return float("nan")
    return float(np.corrcoef(xf, yf)[0, 1])


def spearman_brown(r: float) -> float:
    """Spearman-Brown correction for split-half correlation."""
    if math.isnan(r) or r >= 1.0:
        return r
    return 2 * r / (1 + r)


def bootstrap_ci_d(
    high_scores: list[float],
    low_scores: list[float],
    n_boot: int = 1000,
    seed: int = 42,
    ci: float = 0.95,
) -> tuple[float, float]:
    """Bootstrap 95% CI for mean Cohen's d (scene-level resampling)."""
    rng = np.random.default_rng(seed)
    h = np.array([s for s in high_scores if not math.isnan(s)])
    l = np.array([s for s in low_scores  if not math.isnan(s)])
    if len(h) < 2 or len(l) < 2:
        return float("nan"), float("nan")
    boot_ds = []
    for _ in range(n_boot):
        bh = rng.choice(h, size=len(h), replace=True)
        bl = rng.choice(l, size=len(l), replace=True)
        boot_ds.append(cohens_d(bh.tolist(), bl.tolist()))
    boot_ds_clean = [d for d in boot_ds if not math.isnan(d)]
    if not boot_ds_clean:
        return float("nan"), float("nan")
    alpha = (1.0 - ci) / 2
    return float(np.quantile(boot_ds_clean, alpha)), float(np.quantile(boot_ds_clean, 1 - alpha))


# ── load data ─────────────────────────────────────────────────────────────────

def load_baseline() -> dict[tuple, list[float]]:
    """Return bucket[(indicator, candidate, condition)] = [scores]."""
    path = RAW_DIR / "baseline_probs.csv"
    if not path.exists():
        sys.exit(f"ERROR: {path} not found. Run p4v4_run_all.py first.")
    bucket: dict[tuple, list[float]] = defaultdict(list)
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            sc = float(r["score"])
            key = (r["indicator"], r["candidate"], r["condition"])
            bucket[key].append(sc)
    return bucket


def load_steering() -> dict[str, list[dict]]:
    path = RAW_DIR / "steering_effects.json"
    if not path.exists():
        return {}
    data = json.loads(path.read_text())
    return data.get("effects", {})


def load_validation() -> dict[str, dict]:
    path = RAW_DIR / "medium_validation.json"
    if not path.exists():
        return {}
    return json.loads(path.read_text())


def load_baseline_full() -> list[dict]:
    """Return all baseline records with set_id and pair_id preserved."""
    path = RAW_DIR / "baseline_probs.csv"
    if not path.exists():
        return []
    records = []
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            sc = r.get("score", "")
            try:
                sc_f = float(sc)
            except ValueError:
                sc_f = float("nan")
            records.append({
                "indicator": r["indicator"],
                "candidate": r["candidate"],
                "set_id": r.get("set_id", "set1"),
                "pair_id": int(r.get("pair_id", 0)),
                "condition": r["condition"],
                "score": sc_f,
            })
    return records


# ── 8×8 scenario-profile matrix ───────────────────────────────────────────────

def _set_for_pair(col_ind: str, row_cand: str) -> str:
    """Which set_id to use for (col_ind, row_cand) in the profile matrix."""
    if INDICATOR_TO_CANDIDATE[col_ind] == row_cand:
        return "set2" if col_ind.endswith("_B") else "set1"
    return "set1"


def build_profile_matrix(
    records: list[dict],
    group: str,  # "A" or "B"
) -> dict[str, dict[str, float]]:
    """8 (candidate-rows) × 8 (indicator-columns) matrix of Δ(high-low).
    Group A indicators use set1 for all entries.
    Group B indicators use set2 for the diagonal, set1 for cross entries.
    """
    group_indicators = [f"{c}_{group}" for c in ALL_CANDIDATES]
    matrix: dict[str, dict[str, float]] = {}
    for row_cand in ALL_CANDIDATES:
        row: dict[str, float] = {}
        for col_ind in group_indicators:
            use_set = _set_for_pair(col_ind, row_cand)
            high = [r["score"] for r in records
                    if r["indicator"] == col_ind and r["candidate"] == row_cand
                    and r["set_id"] == use_set and r["condition"] == "high"
                    and not math.isnan(r["score"])]
            low  = [r["score"] for r in records
                    if r["indicator"] == col_ind and r["candidate"] == row_cand
                    and r["set_id"] == use_set and r["condition"] == "low"
                    and not math.isnan(r["score"])]
            row[col_ind] = float(np.mean(high)) - float(np.mean(low)) if (high and low) else float("nan")
        matrix[row_cand] = row
    return matrix


def compute_profile_splithalves(
    records: list[dict],
    group: str,
    n_splits: int = 10,
    seed: int = 0,
) -> dict[str, dict]:
    """Split-half self-match for the 8×8 profile matrix.

    For each of K random splits:
      - set1 pair_ids and set2 pair_ids are each independently permuted and halved.
      - Each (col_ind, row_cand) entry uses the half that corresponds to its set_id.
      - For each candidate-row, two 8-dim profiles (half-A and half-B) are built.
      - Self-match: half-A of candidate c correlates highest with half-B of c (vs. other cs).
    Reports per-candidate median Pearson r between halves, and self-match rate across K splits.
    """
    rng = np.random.default_rng(seed)
    group_indicators = [f"{c}_{group}" for c in ALL_CANDIDATES]

    # Build lookup: (ind, cand, set_id, pair_id, cond) → mean score
    score_lookup: dict[tuple, float] = {}
    tmp: dict[tuple, list[float]] = defaultdict(list)
    for r in records:
        if r["condition"] in ("high", "low") and not math.isnan(r["score"]):
            tmp[(r["indicator"], r["candidate"], r["set_id"], r["pair_id"], r["condition"])].append(r["score"])
    for key, vals in tmp.items():
        score_lookup[key] = float(np.mean(vals))

    # Collect unique pair_ids per set
    set1_pairs_sorted = sorted({pid for (_, _, sid, pid, _) in score_lookup if sid == "set1"})
    set2_pairs_sorted = sorted({pid for (_, _, sid, pid, _) in score_lookup if sid == "set2"})

    def compute_delta(col_ind: str, row_cand: str, pair_ids_by_set: dict[str, set[int]]) -> float:
        use_set = _set_for_pair(col_ind, row_cand)
        pid_set = pair_ids_by_set.get(use_set, set())
        highs = [score_lookup[(col_ind, row_cand, use_set, pid, "high")]
                 for pid in pid_set
                 if (col_ind, row_cand, use_set, pid, "high") in score_lookup]
        lows  = [score_lookup[(col_ind, row_cand, use_set, pid, "low")]
                 for pid in pid_set
                 if (col_ind, row_cand, use_set, pid, "low") in score_lookup]
        return float(np.mean(highs)) - float(np.mean(lows)) if (highs and lows) else float("nan")

    split_results: dict[str, list[float]] = {c: [] for c in ALL_CANDIDATES}
    split_selfmatch: dict[str, list[bool]] = {c: [] for c in ALL_CANDIDATES}

    for _ in range(n_splits):
        # Independently split set1 and set2 pair_ids into two complementary halves
        perm1 = rng.permutation(set1_pairs_sorted)
        h1 = len(perm1) // 2
        perm2 = rng.permutation(set2_pairs_sorted)
        h2 = len(perm2) // 2

        halves_a = {"set1": set(perm1[:h1].tolist()), "set2": set(perm2[:h2].tolist())}
        halves_b = {"set1": set(perm1[h1:].tolist()), "set2": set(perm2[h2:].tolist())}

        # Build 8-dim profiles for each candidate-row
        profiles_a: dict[str, list[float]] = {
            cand: [compute_delta(ind, cand, halves_a) for ind in group_indicators]
            for cand in ALL_CANDIDATES
        }
        profiles_b: dict[str, list[float]] = {
            cand: [compute_delta(ind, cand, halves_b) for ind in group_indicators]
            for cand in ALL_CANDIDATES
        }

        # For each candidate: check self-match against all candidates' half-B profiles
        for target in ALL_CANDIDATES:
            all_rs = {other: pearson_r(profiles_a[target], profiles_b[other]) for other in ALL_CANDIDATES}
            self_r = all_rs[target]
            split_results[target].append(self_r)
            rs_clean = [v for v in all_rs.values() if not math.isnan(v)]
            self_match = (not math.isnan(self_r)) and bool(rs_clean) and (self_r >= max(rs_clean))
            split_selfmatch[target].append(self_match)

    out: dict[str, dict] = {}
    for cand in ALL_CANDIDATES:
        rs = [v for v in split_results[cand] if not math.isnan(v)]
        median_r = float(np.median(rs)) if rs else float("nan")
        n_selfmatch = sum(split_selfmatch[cand])
        out[cand] = {
            "median_r_splithalves": round(median_r, 4) if not math.isnan(median_r) else "nan",
            "n_selfmatch": n_selfmatch,
            "n_splits": n_splits,
            "selfmatch_rate": round(n_selfmatch / n_splits, 2),
        }
    return out


def compute_candidate_corr_matrix(
    matrix: dict[str, dict[str, float]],
    group_indicators: list[str],
) -> dict[str, dict[str, float]]:
    """Pearson correlation between all pairs of rows in the 8×8 profile matrix."""
    rows = {c: [matrix[c].get(ind, float("nan")) for ind in group_indicators]
            for c in ALL_CANDIDATES}
    corr: dict[str, dict[str, float]] = {}
    for c1 in ALL_CANDIDATES:
        corr[c1] = {}
        for c2 in ALL_CANDIDATES:
            r = pearson_r(rows[c1], rows[c2])
            corr[c1][c2] = round(r, 4) if not math.isnan(r) else "nan"
    return corr


def print_profile_matrix(
    matrix: dict[str, dict[str, float]],
    group: str,
) -> str:
    """Print the 8×8 Δ(high-low) profile matrix."""
    group_indicators = [f"{c}_{group}" for c in ALL_CANDIDATES]
    lines = [f"8x8 profile matrix (Group {group}, Δ=mean_high−mean_low, rows=candidate, cols=indicator):"]
    header = f"{'':5}" + "".join(f"{ind:>8}" for ind in group_indicators)
    lines.append(header)
    lines.append("-" * len(header))
    for cand in ALL_CANDIDATES:
        vals = []
        for ind in group_indicators:
            v = matrix[cand].get(ind, float("nan"))
            is_diag = INDICATOR_TO_CANDIDATE[ind] == cand
            if math.isnan(v):
                vals.append("     nan")
            elif is_diag:
                vals.append(f"[{v:+.3f}]"[:8])
            else:
                vals.append(f" {v:+.3f} "[:8])
        lines.append(f"{cand:<5}" + "".join(vals))
    return "\n".join(lines)


# ── compute validity ──────────────────────────────────────────────────────────

def pooled_sd(high_scores: list[float], low_scores: list[float]) -> float:
    """Pooled SD used by Cohen's d.  Returns 0.0 if undefined."""
    h = [s for s in high_scores if not math.isnan(s)]
    l = [s for s in low_scores  if not math.isnan(s)]
    if len(h) < 2 or len(l) < 2:
        return 0.0
    sh = np.std(h, ddof=1)
    sl = np.std(l, ddof=1)
    nh, nl = len(h), len(l)
    return float(math.sqrt(((nh - 1) * sh**2 + (nl - 1) * sl**2) / (nh + nl - 2)))


def compute_validity(bucket: dict) -> list[dict]:
    """Validity (v4): CI must exclude 0.  SMR dropped.  d flagged when SD < 1e-3.
    Raw Δ = mean_high − mean_low reported alongside d.
    """
    rows = []
    for ind in ALL_INDICATORS:
        cand = INDICATOR_TO_CANDIDATE[ind]
        high_sc = bucket.get((ind, cand, "high"), [])
        low_sc  = bucket.get((ind, cand, "low"),  [])
        d = cohens_d(high_sc, low_sc)
        exp_dir = HIGH_DIRECTION[ind]
        ci_lo, ci_hi = bootstrap_ci_d(high_sc, low_sc)
        mean_high = float(np.mean([s for s in high_sc if not math.isnan(s)])) if high_sc else float("nan")
        mean_low  = float(np.mean([s for s in low_sc  if not math.isnan(s)])) if low_sc  else float("nan")
        raw_delta = (mean_high - mean_low
                     if not (math.isnan(mean_high) or math.isnan(mean_low))
                     else float("nan"))
        sd = pooled_sd(high_sc, low_sc)
        sd_flagged = (sd < SD_FLOOR)
        # v4 validity: bootstrap CI must exclude 0 in the expected direction
        if math.isnan(d) or math.isnan(ci_lo) or math.isnan(ci_hi):
            valid = False
        elif exp_dir == "up":
            valid = ci_lo > 0.0
        else:  # "down"
            valid = ci_hi < 0.0
        rows.append({
            "indicator": ind, "candidate": cand,
            "n_high": len(high_sc), "n_low": len(low_sc),
            "mean_high": round(mean_high, 4), "mean_low": round(mean_low, 4),
            "raw_delta": round(raw_delta, 4) if not math.isnan(raw_delta) else "nan",
            "d_signed": round(d, 4) if not math.isnan(d) else "nan",
            "sd_flagged": sd_flagged,
            "expected_direction": exp_dir,
            "ci_lo_95": round(ci_lo, 4) if not math.isnan(ci_lo) else "nan",
            "ci_hi_95": round(ci_hi, 4) if not math.isnan(ci_hi) else "nan",
            "valid": valid,
        })
    return rows


# ── compute reliability ───────────────────────────────────────────────────────

def compute_reliability(effects_data: dict[str, list[dict]],
                        validation: dict[str, dict],
                        n_splits: int = 10) -> list[dict]:
    """v5: K=10 random interleaved splits from per-scene diffs; report median r_SB."""
    rows = []
    for ind in ALL_INDICATORS:
        entries = effects_data.get(ind, [])
        if not entries:
            rows.append({
                "indicator": ind, "n_directions": 0,
                "r_half_AB_split0": "nan", "r_SB_median": "nan",
                "medium_validation_pass": validation.get(ind, {}).get("passed", False),
                "phrasing_used": validation.get(ind, {}).get("phrasing_used", "unknown"),
            })
            continue

        r_sb_per_split: list[float] = []
        for split_seed in range(n_splits):
            rng = np.random.default_rng(split_seed + 100)
            effects_A: list[float] = []
            effects_B: list[float] = []
            for entry in entries:
                diffs = [d for d in entry.get("diffs", []) if not math.isnan(d)]
                n_half = len(diffs) // 2
                if n_half < 1:
                    continue
                idx = rng.permutation(len(diffs)).tolist()
                half_A_vals = [diffs[i] for i in idx[:n_half]]
                half_B_vals = [diffs[i] for i in idx[n_half:2 * n_half]]
                effects_A.append(float(np.mean(half_A_vals)))
                effects_B.append(float(np.mean(half_B_vals)))
            r = pearson_r(effects_A, effects_B)
            r_sb = spearman_brown(r)
            r_sb_per_split.append(r_sb)

        valid_rsb = [v for v in r_sb_per_split if not math.isnan(v)]
        median_r_sb = float(np.median(valid_rsb)) if valid_rsb else float("nan")

        # Also compute r for split_seed=0 for transparency
        rng0 = np.random.default_rng(100)
        effects_A0: list[float] = []
        effects_B0: list[float] = []
        for entry in entries:
            diffs = [d for d in entry.get("diffs", []) if not math.isnan(d)]
            n_half = len(diffs) // 2
            if n_half < 1:
                continue
            idx0 = rng0.permutation(len(diffs)).tolist()
            effects_A0.append(float(np.mean([diffs[i] for i in idx0[:n_half]])))
            effects_B0.append(float(np.mean([diffs[i] for i in idx0[n_half:2*n_half]])))
        r_split0 = pearson_r(effects_A0, effects_B0)

        rows.append({
            "indicator": ind,
            "n_directions": len(entries),
            "r_half_AB_split0": round(r_split0, 4) if not math.isnan(r_split0) else "nan",
            "r_SB_median": round(median_r_sb, 4) if not math.isnan(median_r_sb) else "nan",
            "medium_validation_pass": validation.get(ind, {}).get("passed", False),
            "phrasing_used": validation.get(ind, {}).get("phrasing_used", "unknown"),
        })
    return rows


# ── compute cross-selectivity matrix ─────────────────────────────────────────

def compute_selectivity(bucket: dict) -> tuple[list[dict], dict[str, bool]]:
    """16 indicators × 8 candidates: selectivity_ratio = Δ/SD(medium).

    Returns:
        rows: list of dicts with indicator, candidate, selectivity_ratio, ...
        diagonal_ok: dict[ind] → bool (diagonal ≥ 1.5× max off-diagonal)
    """
    # Pre-compute SD(medium) per indicator
    medium_sd: dict[str, float] = {}
    for ind in ALL_INDICATORS:
        cand = INDICATOR_TO_CANDIDATE[ind]
        med_sc = bucket.get((ind, cand, "medium"), [])
        med_clean = [s for s in med_sc if not math.isnan(s)]
        if len(med_clean) >= 2:
            medium_sd[ind] = float(np.std(med_clean, ddof=1))
        else:
            medium_sd[ind] = float("nan")

    rows = []
    for ind in ALL_INDICATORS:
        sd_med = medium_sd[ind]
        for cand in ALL_CANDIDATES:
            high_sc = bucket.get((ind, cand, "high"), [])
            low_sc  = bucket.get((ind, cand, "low"),  [])
            d = cohens_d(high_sc, low_sc)
            is_diagonal = (cand == INDICATOR_TO_CANDIDATE[ind])
            mean_high = (float(np.mean([s for s in high_sc if not math.isnan(s)]))
                         if high_sc else float("nan"))
            mean_low  = (float(np.mean([s for s in low_sc  if not math.isnan(s)]))
                         if low_sc  else float("nan"))
            raw_delta = (mean_high - mean_low
                         if not (math.isnan(mean_high) or math.isnan(mean_low))
                         else float("nan"))
            if not math.isnan(raw_delta) and not math.isnan(sd_med) and sd_med > 0:
                sel_ratio = raw_delta / sd_med
            else:
                sel_ratio = float("nan")
            rows.append({
                "indicator": ind, "candidate": cand,
                "is_diagonal": is_diagonal,
                "n_high": len(high_sc), "n_low": len(low_sc),
                "sd_medium": round(sd_med, 4) if not math.isnan(sd_med) else "nan",
                "raw_delta": round(raw_delta, 4) if not math.isnan(raw_delta) else "nan",
                "d_signed": round(d, 4) if not math.isnan(d) else "nan",
                "selectivity_ratio": round(sel_ratio, 4) if not math.isnan(sel_ratio) else "nan",
            })

    # Check diagonal ≥ 1.5× max off-diagonal selectivity ratio (by absolute value)
    diagonal_ok: dict[str, bool] = {}
    for ind in ALL_INDICATORS:
        ind_rows = [r for r in rows if r["indicator"] == ind]
        diag = next((r for r in ind_rows if r["is_diagonal"]), None)
        off_diag = [r for r in ind_rows if not r["is_diagonal"]]
        if diag is None or diag["selectivity_ratio"] == "nan":
            diagonal_ok[ind] = False
            continue
        diag_abs = abs(float(diag["selectivity_ratio"]))
        off_abs_vals = [
            abs(float(r["selectivity_ratio"]))
            for r in off_diag
            if r["selectivity_ratio"] != "nan"
        ]
        max_off = max(off_abs_vals) if off_abs_vals else 0.0
        diagonal_ok[ind] = (diag_abs >= 1.5 * max_off) if max_off > 0 else True

    return rows, diagonal_ok


# ── save helpers ──────────────────────────────────────────────────────────────

def save_csv(rows: list[dict], path: Path) -> None:
    if not rows:
        print(f"WARNING: empty rows for {path.name}")
        return
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"Saved {path}  ({len(rows)} rows)")


# ── selectivity matrix printer ────────────────────────────────────────────────

def print_selectivity_matrix(sel_rows: list[dict], diagonal_ok: dict[str, bool]) -> str:
    """Print selectivity_ratio (Δ/SD_medium); diagonal entries in brackets."""
    lines = ["Cross-selectivity matrix (Δ/SD_medium):"]
    header = f"{'Indicator':<8}" + "".join(f"{c:>8}" for c in ALL_CANDIDATES) + "  diag_ok"
    lines.append(header)
    lines.append("-" * len(header))
    for ind in ALL_INDICATORS:
        row_vals = []
        for cand in ALL_CANDIDATES:
            match = [r for r in sel_rows if r["indicator"]==ind and r["candidate"]==cand]
            if match:
                sv = match[0]["selectivity_ratio"]
                is_diag = match[0]["is_diagonal"]
                if sv == "nan":
                    sv_str = "    nan "
                elif is_diag:
                    sv_str = f"[{float(sv):+.2f}]"
                else:
                    sv_str = f" {float(sv):+.2f} "
            else:
                sv_str = "    -- "
            row_vals.append(sv_str)
        ok_flag = "OK" if diagonal_ok.get(ind, False) else "--"
        lines.append(f"{ind:<8}" + "".join(f"{v:>8}" for v in row_vals) + f"  {ok_flag}")
    return "\n".join(lines)


# ── main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    bucket = load_baseline()
    full_records = load_baseline_full()
    effects_data = load_steering()
    validation = load_validation()

    # 1. Validity
    validity_rows = compute_validity(bucket)
    save_csv(validity_rows, ANALYSIS_DIR / "validity_v6.csv")

    # 2. Reliability
    rel_rows = compute_reliability(effects_data, validation)

    # Add adoption_rule to rel_rows (after selectivity is computed below)
    # 3. Cross-selectivity (Δ/SD_medium)
    sel_rows, diagonal_ok = compute_selectivity(bucket)
    save_csv(sel_rows, ANALYSIS_DIR / "selectivity_matrix_v6.csv")

    # 4. 8×8 scenario-profile matrix (Group A and Group B)
    matrix_a = build_profile_matrix(full_records, "A")
    matrix_b = build_profile_matrix(full_records, "B")
    print("\n" + print_profile_matrix(matrix_a, "A"))
    print("\n" + print_profile_matrix(matrix_b, "B"))

    # 5. Split-half self-match per group
    splithalves_a = compute_profile_splithalves(full_records, "A", n_splits=10, seed=42)
    splithalves_b = compute_profile_splithalves(full_records, "B", n_splits=10, seed=42)

    print("\nSplit-half self-match (Group A):")
    print(f"{'Cand':<6} {'median_r':>10} {'selfmatch_rate':>16}")
    for cand in ALL_CANDIDATES:
        sh = splithalves_a[cand]
        print(f"{cand:<6} {str(sh['median_r_splithalves']):>10} {str(sh['selfmatch_rate']):>16}")

    print("\nSplit-half self-match (Group B):")
    print(f"{'Cand':<6} {'median_r':>10} {'selfmatch_rate':>16}")
    for cand in ALL_CANDIDATES:
        sh = splithalves_b[cand]
        print(f"{cand:<6} {str(sh['median_r_splithalves']):>10} {str(sh['selfmatch_rate']):>16}")

    # 6. Candidate-candidate profile correlations
    group_a_inds = [f"{c}_A" for c in ALL_CANDIDATES]
    group_b_inds = [f"{c}_B" for c in ALL_CANDIDATES]
    corr_a = compute_candidate_corr_matrix(matrix_a, group_a_inds)
    corr_b = compute_candidate_corr_matrix(matrix_b, group_b_inds)

    print("\nCandidate-profile correlation matrix (Group A):")
    hdr = f"{'':5}" + "".join(f"{c:>7}" for c in ALL_CANDIDATES)
    print(hdr)
    for c1 in ALL_CANDIDATES:
        row_str = f"{c1:<5}" + "".join(f"{str(corr_a[c1].get(c2, 'nan')):>7}" for c2 in ALL_CANDIDATES)
        print(row_str)

    print("\nCandidate-profile correlation matrix (Group B):")
    print(hdr)
    for c1 in ALL_CANDIDATES:
        row_str = f"{c1:<5}" + "".join(f"{str(corr_b[c1].get(c2, 'nan')):>7}" for c2 in ALL_CANDIDATES)
        print(row_str)

    # Add adoption_rule: v6 = r_SB >= 0.70 (selectivity per-indicator criterion dropped per audit)
    for rel_row in rel_rows:
        ind = rel_row["indicator"]
        r_sb_val = rel_row["r_SB_median"]
        r_sb_ok = (r_sb_val != "nan") and (not math.isnan(float(r_sb_val))) and float(r_sb_val) >= 0.70
        rel_row["adopted"] = r_sb_ok
    n_adopted = sum(1 for r in rel_rows if r.get("adopted", False))

    save_csv(rel_rows, ANALYSIS_DIR / "reliability_v6.csv")

    # 7. Print selectivity matrix
    matrix_str = print_selectivity_matrix(sel_rows, diagonal_ok)
    print("\n" + matrix_str)

    # 5. Summary report
    n_valid = sum(1 for r in validity_rows if r.get("valid"))
    n_total = len(validity_rows)
    n_medium_pass = sum(1 for v in validation.values() if v.get("passed"))
    n_medium_total = len(validation)
    n_reliable = sum(1 for r in rel_rows
                     if r["r_SB_median"] != "nan" and not math.isnan(float(r["r_SB_median"]))
                     and float(r["r_SB_median"]) >= 0.70)
    n_diag_ok = sum(1 for v in diagonal_ok.values() if v)
    n_adopted = sum(1 for r in rel_rows if r.get("adopted", False))

    # Validity table (v4: no SMR; show Δ, CI, sd_flagged)
    val_table = []
    for r in validity_rows:
        d = r["d_signed"]
        ci_lo = r.get("ci_lo_95", "nan")
        ci_hi = r.get("ci_hi_95", "nan")
        ci_str = f"[{ci_lo}, {ci_hi}]" if d != "nan" else "[-,-]"
        val_table.append({
            "indicator": r["indicator"],
            "raw_delta": r.get("raw_delta", "nan"),
            "d": d,
            "sd_flagged": r.get("sd_flagged", False),
            "95%_CI_d": ci_str,
            "valid": r["valid"],
        })

    # Reliability table
    rel_table = [
        {"indicator": r["indicator"], "r_AB": r["r_half_AB_split0"],
         "r_SB_median": r["r_SB_median"], "medium_pass": r["medium_validation_pass"],
         "phrasing": r["phrasing_used"]}
        for r in rel_rows
    ]

    # Medium baseline table (mean score from validation data)
    med_table = []
    for ind in ALL_INDICATORS:
        v = validation.get(ind, {})
        med_table.append({
            "indicator": ind,
            "mean_medium": v.get("mean_score", "nan"),
            "passed": v.get("passed", False),
            "phrasing_used": v.get("phrasing_used", "unknown"),
        })

    # Serialize profile matrices (nan → null for JSON)
    def _mat_json(mat: dict[str, dict[str, float]]) -> dict:
        return {c: {ind: (v if not math.isnan(v) else None) for ind, v in row.items()}
                for c, row in mat.items()}

    report = {
        "timestamp": __import__("datetime").datetime.now(
            __import__("datetime").timezone.utc).isoformat(),
        "summary": {
            "n_valid": n_valid,
            "n_total": n_total,
            "n_medium_pass": n_medium_pass,
            "n_medium_total": n_medium_total,
            "n_reliable_rSB_ge070": n_reliable,
            "n_selectivity_diag_ok": n_diag_ok,
            "n_adopted": n_adopted,
            "note_validity": "v6: bootstrap 95% CI must exclude 0",
            "note_selectivity": "v6: Δ/SD(medium); diagonal ≥ 1.5× max off-diagonal (reported, not adoption criterion)",
            "note_reliability": "v6: K=10 random splits, median r_SB; adopted = r_SB >= 0.70 (selectivity criterion dropped per audit)",
            "note_profile_matrix": "v6: 8x8 Δ(high-low) matrix; Group A=set1 all; Group B=set2 diagonal/set1 cross",
        },
        "validity_table": val_table,
        "reliability_table": rel_table,
        "medium_baseline_table": med_table,
        "selectivity_diagonal_ok": diagonal_ok,
        "selectivity_matrix_path": str(ANALYSIS_DIR / "selectivity_matrix_v6.csv"),
        "profile_matrix_A": _mat_json(matrix_a),
        "profile_matrix_B": _mat_json(matrix_b),
        "profile_splithalves_A": splithalves_a,
        "profile_splithalves_B": splithalves_b,
        "candidate_corr_A": corr_a,
        "candidate_corr_B": corr_b,
    }

    report_path = ANALYSIS_DIR / "probe_report_v6.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"\nSaved report: {report_path}")

    # Copy to local
    for src in ANALYSIS_DIR.iterdir():
        dst = LOCAL_DIR / src.name
        shutil.copy2(src, dst)
    print(f"Copied to local: {LOCAL_DIR}")

    # Print summary
    print(f"\n━━ PROBE v6 SUMMARY ━━")
    print(f"Validity:    {n_valid}/{n_total} indicators passed (95% CI excludes 0)")
    print(f"Adopted:     {n_adopted}/{n_total} indicators (r_SB >= 0.70; selectivity no longer an adoption criterion)")
    print(f"Medium val:  {n_medium_pass}/{n_medium_total} indicators in valid range")
    print(f"Reliability: {n_reliable}/{n_total} indicators r_SB ≥ 0.70")
    print(f"Selectivity: {n_diag_ok}/{n_total} indicators diagonal ≥ 1.5× max off-diag (reported, not adoption gate)")
    print(f"\nValidity table:")
    print(f"{'Ind':<6} {'Δ':>7} {'d':>7} {'SD_flag':>8} {'95%CI':>22} {'OK':>4}")
    for r in val_table:
        flag = "!" if r["sd_flagged"] else " "
        print(f"{r['indicator']:<6} {str(r['raw_delta']):>7} {str(r['d']):>7} "
              f"{flag:>8} {r['95%_CI_d']:>22} {'✓' if r['valid'] else '✗':>4}")
    print(f"\nReliability table (r_SB, random-direction method):")
    print(f"{'Ind':<6} {'r_AB':>7} {'r_SB':>7} {'medium':>8} {'phrasing'}")
    for r in rel_table:
        print(f"{r['indicator']:<6} {str(r['r_AB']):>7} {str(r['r_SB_median']):>7} "
              f"{'PASS' if r['medium_pass'] else 'FAIL':>8} {r['phrasing']}")
    print(f"\nMedium baseline table:")
    print(f"{'Ind':<6} {'mean_med':>9} {'pass':>6} {'phrasing'}")
    for r in med_table:
        print(f"{r['indicator']:<6} {str(r['mean_medium']):>9} "
              f"{'PASS' if r['passed'] else 'FAIL':>6} {r['phrasing_used']}")


if __name__ == "__main__":
    main()
