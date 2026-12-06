"""
stage2_group_a.py – Stage 2: Group A signatures + axis extraction (Llama-3.1).
=============================================================================
Prerequisites: stage1_DONE.json present and verified.

What this script does (requires GPU):
  A. Determinism check: run baseline twice, verify max diff < 0.001
  B. Run all 36 emotion directions + 8 candidates + 1000 random on Group A prompts
     (8 indicators × 30 medium scenarios = 240 prompts)
  C. PCA + parallel analysis on 36 × 8 emotion signature matrix (§5)
  D. Varimax rotation if ≥2 PCs retained
  E. Axis extraction: weighted sum of 36 emotion directions (§5)
  F. Check if PC1 variance > 50% (§5 extra analysis flag)
  G. SAVE axes + write stage2_DONE.json
  H. *** STOP *** — hash must be published before Stage 3

Outputs in RESULTS_DIR:
  sig_emotion_a.npy        - (36, 8) emotion direction group A signatures
  sig_candidate_a.npy      - (8, 8) candidate direction group A signatures
  sig_random_a.npy         - (1000, 8) random direction group A signatures
  sig_emotion_a_meta.json  - emotion direction names/groups metadata
  pca_result_a.json        - PCA + parallel analysis result (excluding numpy arrays)
  axes.npz                 - {axis_i_direction, axis_i_loadings, ...} + n_retained
  axes_meta.json           - axis metadata (loadings, dominant emo, PC %)
  kl_random.npy            - (1000,) KL per random direction
  final_norm_random.npy    - (1000,) final-layer norm per random direction
  stage2_env_log.json
  stage2_DONE.json         ← publish SHA-256 BEFORE running Stage 3
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from common import (
    INDICATORS, INDICATOR_NAMES, N_IND, GROUP_A, GROUP_B,
    FORMAT_PLAIN, FORMAT_CHAT,
    RESULTS_DIR, HIDDEN_DIM, N_RANDOM_DIRS, RANDOM_DIR_SEED,
    BATCH_SZ, N_FINAL_LAYER,
    build_prompt,
    load_scenarios, build_all_medium_prompts,
    pca_parallel_analysis_prereg, extract_axes,
    get_env_log, write_done_marker, check_done_marker, sha256_file,
    load_model_and_tok, precompute_baseline, run_direction,
    make_random_directions,
)

OUT_DIR = RESULTS_DIR
N_EMO_DIRS = 36  # expected; verified against loaded file


def load_stage0_outputs() -> tuple:
    """Load all Stage 0 outputs needed for Stage 2."""
    # Emotion directions
    emo_path = OUT_DIR / "emotion_directions.npy"
    emo_meta = json.loads((OUT_DIR / "emotion_names.json").read_text())
    D_emo = np.load(str(emo_path)).astype(np.float64)  # (36, 4096)
    emo_names  = emo_meta["names"]
    emo_groups = emo_meta["groups"]
    print(f"  Emotion directions: {D_emo.shape}")
    if D_emo.shape[0] != N_EMO_DIRS:
        raise ValueError(
            f"Expected {N_EMO_DIRS} emotion directions, got {D_emo.shape[0]}.\n"
            "Check directions_L6.npz assembly.")

    # Candidate directions
    cand_path = OUT_DIR / "candidate_directions.npz"
    cp = np.load(str(cand_path), allow_pickle=True)
    cand_names = cp["names"].tolist()
    cand_dirs: dict[str, np.ndarray] = {}
    for name in cand_names:
        cand_dirs[name] = cp[name].astype(np.float64)

    # Random directions
    R_dirs = np.load(str(OUT_DIR / "random_directions.npy")).astype(np.float64)
    assert R_dirs.shape == (N_RANDOM_DIRS, HIDDEN_DIM)

    # Massive dims
    md_stats = json.loads((OUT_DIR / "massive_dims.json").read_text())
    massive_dims = np.array(md_stats["massive_dims"], dtype=np.int64)

    # AUC results (to know which candidates passed)
    auc_res = json.loads((OUT_DIR / "auc_results.json").read_text())
    passed_cands = [v for v, r in auc_res.items() if r["pass"]]

    return D_emo, emo_names, emo_groups, cand_dirs, cand_names, R_dirs, massive_dims, passed_cands


def run_directions_group_a(
    tok, model,
    directions: dict[str, np.ndarray],  # name → (HIDDEN_DIM,)
    alpha: float,
    prompts_a: list[str],
    cfgs_a: list[dict],
    ind_idxs_a: list[int],
    u_scores: np.ndarray,
    base_final_h: np.ndarray,
    u_logits: "np.ndarray | None",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Run all named directions on Group A prompts and collect signatures.
    Returns: signatures (n_dirs, 8), kl_means (n_dirs,), final_norms (n_dirs,).
    """
    n_g = len(GROUP_A)
    n_dirs = len(directions)
    names = list(directions.keys())
    sigs   = np.zeros((n_dirs, n_g), dtype=np.float64)
    kls    = np.zeros(n_dirs, dtype=np.float64)
    fnorms = np.zeros(n_dirs, dtype=np.float64)

    for i, name in enumerate(names):
        t0 = time.time()
        res = run_direction(
            tok, model, directions[name], alpha,
            prompts_a, cfgs_a, ind_idxs_a, u_scores,
            base_final_h, u_logits, n_g)
        sigs[i]   = res["sig"]
        kls[i]    = res["kl_mean"]
        fnorms[i] = res["final_norm_mean"]
        if (i + 1) % 10 == 0 or i == n_dirs - 1:
            print(f"    {i+1}/{n_dirs} ({name}) sig={res['sig'][:3]} in {time.time()-t0:.1f}s")

    return sigs, kls, fnorms


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    import os
    parser = argparse.ArgumentParser(
        description="Stage 2: Group A signatures + axis extraction")
    parser.add_argument("--format", default=FORMAT_CHAT,
                        choices=[FORMAT_PLAIN, FORMAT_CHAT])
    parser.add_argument("--alpha", type=float, default=None,
                        help="Override alpha (default: alpha of the Llama indicator check, v6 rule)")
    args = parser.parse_args()

    assert "CUDA_VISIBLE_DEVICES" in os.environ

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # Llama indicator check (frozen v6 checks) must pass for group A (v1.2; replaces the
    # stage-1 marker, whose r_SB was computed with alpha = 0)
    # Prereg §3.3: indicators failing the frozen v6 checks on Llama are dropped for this
    # model; stage 2 uses the adopted group-A indicators only (v1.3). The module-level
    # GROUP_A is rebound so every use below (prompts, signatures, PCA, metadata) follows.
    from common import indicator_check_adopted, indicator_check_alpha
    global GROUP_A
    chk = indicator_check_adopted("A")
    print(f"[GATE] Llama indicator check, group A: adopted={chk['adopted']} dropped={chk['dropped']}")
    if len(chk["adopted"]) < 2:
        raise RuntimeError("[GATE] fewer than 2 group-A indicators adopted; stop.")
    GROUP_A = chk["adopted"]
    (OUT_DIR / "group_a_indicators_used.json").write_text(json.dumps(chk, indent=2))
    # Also verify stage0 DONE
    check_done_marker(OUT_DIR, "stage0", [
        "emotion_directions.npy",
        "candidate_directions.npz",
        "random_directions.npy",
        "massive_dims.json",
    ])

    fmt = args.format
    t_start = time.time()
    print(f"\n{'='*60}")
    print("Stage 2: Llama-3.1 Group A signatures + axis extraction")
    print(f"FORMAT={fmt}  RESULTS_DIR={OUT_DIR}")
    print(f"{'='*60}\n")

    # Load stage0 outputs
    (D_emo, emo_names, emo_groups, cand_dirs, cand_names,
     R_dirs, massive_dims, passed_cands) = load_stage0_outputs()

    # Load scenarios and build Group A prompts
    scenarios = load_scenarios()
    # prompts are built after model loading (chat format needs the tokenizer)

    # Load model
    tok, model = load_model_and_tok()

    # Rebuild prompts with real tok (needed for chat format)
    prompts_a, cfgs_a, ind_idxs_a = build_all_medium_prompts(
        tok, scenarios, GROUP_A, fmt)
    n_g = len(GROUP_A)

    # --- Alpha computation ---
    if args.alpha is not None:
        alpha = args.alpha
        print(f"\n[alpha] Using provided alpha={alpha:.4f}")
    else:
        # prereg §3.3 v2.5: alpha as in v6 (system + scenario chat prompt, no question,
        # no generation prompt); taken from the Llama indicator check, which ran that code (v1.2)
        alpha = indicator_check_alpha()
        print(f"\n[alpha] alpha = {alpha:.4f} (v6 rule, from the Llama indicator check)")
    (OUT_DIR / "alpha.json").write_text(json.dumps({"alpha": alpha, "format": fmt}))

    # --- Baseline (run twice for determinism check) ---
    print("\n[A] Baseline runs (Group A) ...")
    u_scores_1, base_final_h_1, u_logits_1 = precompute_baseline(tok, model, prompts_a, cfgs_a, 1)
    u_scores_2, base_final_h_2, u_logits_2 = precompute_baseline(tok, model, prompts_a, cfgs_a, 2)
    max_diff = float(np.max(np.abs(u_scores_1.astype(np.float64) -
                                    u_scores_2.astype(np.float64))))
    print(f"  Determinism: max|run1-run2| = {max_diff:.6f}")
    if max_diff > 1e-3:
        print("  [WARNING] Baseline not deterministic! Proceeding with run-1.")
    u_scores    = u_scores_1
    base_final_h = base_final_h_1
    u_logits     = u_logits_1
    np.save(str(OUT_DIR / "baseline_det_check_a.npy"),
            np.abs(u_scores_1 - u_scores_2))

    # --- Emotion direction signatures (Group A) ---
    print(f"\n[B] Running {N_EMO_DIRS} emotion directions on Group A ...")
    emo_dir_dict = {f"emo_{i:02d}_{emo_names[i]}": D_emo[i]
                    for i in range(N_EMO_DIRS)}
    sig_emo_a, kl_emo, fnorm_emo = run_directions_group_a(
        tok, model, emo_dir_dict, alpha,
        prompts_a, cfgs_a, ind_idxs_a,
        u_scores, base_final_h, u_logits)
    np.save(str(OUT_DIR / "sig_emotion_a.npy"), sig_emo_a.astype(np.float32))
    (OUT_DIR / "sig_emotion_a_meta.json").write_text(json.dumps({
        "names": emo_names, "groups": emo_groups,
        "group_a_indicators": GROUP_A,
    }, indent=2))
    print(f"  Saved sig_emotion_a.npy ({sig_emo_a.shape})")

    # --- Candidate direction signatures (Group A) ---
    print(f"\n[B2] Running {len(passed_cands)} candidate directions on Group A ...")
    cand_dir_dict = {v: cand_dirs[v] for v in passed_cands if v in cand_dirs}
    sig_cand_a, kl_cand, fnorm_cand = run_directions_group_a(
        tok, model, cand_dir_dict, alpha,
        prompts_a, cfgs_a, ind_idxs_a,
        u_scores, base_final_h, u_logits)
    np.save(str(OUT_DIR / "sig_candidate_a.npy"), sig_cand_a.astype(np.float32))
    (OUT_DIR / "sig_candidate_a_meta.json").write_text(json.dumps({
        "passed_cands": passed_cands,
        "group_a_indicators": GROUP_A,
    }, indent=2))

    # --- Random direction signatures (Group A) ---
    print(f"\n[B3] Running {N_RANDOM_DIRS} random directions on Group A ...")
    # This is the most expensive step: 1000 directions × 240 prompts
    sig_rand_a  = np.zeros((N_RANDOM_DIRS, n_g), dtype=np.float64)
    kl_rand_a   = np.zeros(N_RANDOM_DIRS, dtype=np.float64)
    fnorm_rand_a = np.zeros(N_RANDOM_DIRS, dtype=np.float64)
    t0 = time.time()
    for i in range(N_RANDOM_DIRS):
        res = run_direction(
            tok, model, R_dirs[i], alpha,
            prompts_a, cfgs_a, ind_idxs_a,
            u_scores, base_final_h, u_logits, n_g)
        sig_rand_a[i]   = res["sig"]
        kl_rand_a[i]    = res["kl_mean"]
        fnorm_rand_a[i] = res["final_norm_mean"]
        if (i + 1) % 100 == 0:
            eta = (time.time() - t0) / (i + 1) * (N_RANDOM_DIRS - i - 1)
            print(f"    {i+1}/{N_RANDOM_DIRS} (ETA: {eta/60:.1f} min)")
    print(f"  Random dirs done in {time.time()-t0:.1f}s")
    np.save(str(OUT_DIR / "sig_random_a.npy"), sig_rand_a.astype(np.float32))
    np.save(str(OUT_DIR / "kl_random.npy"), kl_rand_a.astype(np.float32))
    np.save(str(OUT_DIR / "final_norm_random.npy"), fnorm_rand_a.astype(np.float32))

    # --- PCA + parallel analysis (§5) ---
    print("\n[C] PCA + parallel analysis on 36 × 8 emotion signature matrix ...")
    pca_result = pca_parallel_analysis_prereg(
        sig_emo_a,                        # (36, 8)
        sig_rand_a,                        # (1000, 8)
        GROUP_A,
    )
    n_retained = pca_result["n_retained"]
    pct_exp    = pca_result["pct_explained"]
    print(f"  Eigenvalues: {[round(v, 3) for v in pca_result['eigenvalues'][:4]]}")
    print(f"  PA 95th:     {[round(v, 3) for v in pca_result['pa_95th'][:4]]}")
    print(f"  n_retained:  {n_retained}")
    print(f"  PC1 var%:    {pct_exp[0]:.1f}%  (> 50% = {pca_result['pc1_gt_50']})")

    # Serialize PCA result (excluding numpy arrays)
    pca_json = {k: v for k, v in pca_result.items()
                if not isinstance(v, np.ndarray)}
    pca_json["eigenvalues"] = [round(x, 6) for x in pca_json["eigenvalues"]]
    pca_json["pa_95th"]     = [round(x, 6) for x in pca_json["pa_95th"]]
    pca_json["pct_explained"] = [round(x, 2) for x in pca_json["pct_explained"]]
    (OUT_DIR / "pca_result_a.json").write_text(json.dumps(pca_json, indent=2))

    # --- Axis extraction ---
    print("\n[D] Extracting axes ...")
    axes = extract_axes(pca_result, D_emo, massive_dims)

    # Save axis directions as NPZ
    save_dict: dict = {}
    for i, ax in enumerate(axes):
        save_dict[f"axis_{i}_direction"] = np.array(ax["direction"], dtype=np.float32)
    save_dict["n_retained"] = np.array([n_retained])
    np.savez(str(OUT_DIR / "axes.npz"), **save_dict)

    # Save axis metadata as JSON
    axes_meta = []
    for i, ax in enumerate(axes):
        axes_meta.append({
            "axis_idx": i,
            "dominant_emo_idx": ax["dominant_emo_idx"],
            "dominant_emo_name": emo_names[ax["dominant_emo_idx"]],
            "dominant_emo_group": emo_groups[ax["dominant_emo_idx"]],
            "dominant_emo_projection": round(ax["dominant_emo_projection"], 4),
            "loadings": {k: round(v, 4) for k, v in ax["loadings"].items()},
            "pc_scores_on_36": [round(v, 4) for v in ax["pc_scores"]],
        })
    (OUT_DIR / "axes_meta.json").write_text(json.dumps({
        "n_retained": n_retained,
        "group_a_indicators": GROUP_A,
        "axes": axes_meta,
        "pct_explained_first4": [round(p, 2) for p in pct_exp[:4]],
        "pc1_gt_50": pca_result["pc1_gt_50"],
        "note_pc1_gt_50": (
            "§5: if PC1 > 50% of random-direction variance, also run "
            "'exclude PC1' robustness analysis after main results."
            if pca_result["pc1_gt_50"] else
            "PC1 <= 50%, no extra robustness required by §5."
        ),
    }, indent=2))
    print(f"  Extracted {n_retained} axes.")
    for i, ax in enumerate(axes_meta):
        print(f"  Axis {i}: dominant={ax['dominant_emo_name']} "
              f"group={ax['dominant_emo_group']} "
              f"projection={ax['dominant_emo_projection']:.3f}")

    # --- Env log + DONE marker ---
    env = get_env_log("stage2", {
        "format": fmt,
        "alpha": alpha,
        "n_emo_dirs": N_EMO_DIRS,
        "n_cand_dirs": len(passed_cands),
        "n_random_dirs": N_RANDOM_DIRS,
        "n_retained": n_retained,
        "pct_explained_pc1": round(pct_exp[0], 2),
        "baseline_det_max_diff": max_diff,
    })
    (OUT_DIR / "stage2_env_log.json").write_text(json.dumps(env, indent=2))

    output_files = [
        "sig_emotion_a.npy",
        "sig_candidate_a.npy",
        "sig_random_a.npy",
        "kl_random.npy",
        "final_norm_random.npy",
        "axes.npz",
        "axes_meta.json",
        "pca_result_a.json",
        "stage2_env_log.json",
    ]
    files_hashes = {f: sha256_file(OUT_DIR / f) for f in output_files}
    write_done_marker(OUT_DIR, "stage2", files_hashes)

    print(f"\n{'='*60}")
    print(f"Stage 2 complete in {time.time()-t_start:.1f}s")
    print(f"{'='*60}\n")
    print("*** STOP ***")
    print("Publish stage2_DONE.json SHA-256 to public repository before running Stage 3.")
    print(f"Hash: {files_hashes['axes.npz'][:16]}... (see stage2_DONE.json)")
    print(f"axes.npz SHA-256: {files_hashes['axes.npz']}")


if __name__ == "__main__":
    main()
