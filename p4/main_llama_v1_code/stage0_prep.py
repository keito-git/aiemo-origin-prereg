"""
stage0_prep.py – Stage 0: direction preparation for Llama-3.1 P4 main run.
==========================================================================
Prerequisites (run by launch_stage0.sh before this script):
  1. extract_stimuli.py  → {RESULTS_DIR}/stimuli_v3.json
  2. p4_directions.py sun-va    → {RESULTS_DIR}/sun_va_L6.npz
  3. p4_directions.py cat       → {RESULTS_DIR}/cat_L6.npz
  4. p4_directions.py vad-ext   (emobank) → {RESULTS_DIR}/vad_emobank_L6.npz
  5. p4_directions.py vad-ext   (nrc)     → {RESULTS_DIR}/vad_nrc_L6.npz
  6. p4_directions.py contrast  → {RESULTS_DIR}/contrast_v1_L6.npz
  7. p4_directions.py assemble  → {RESULTS_DIR}/directions_L6.npz  (36 dirs)

What this script does (requires GPU):
  A. Load all stimuli texts (candidate + emotion direction stimuli from data files)
  B. Encode all texts with Llama at STEER_LAYER=13 to compute massive dims (§3.1)
     §3.3 v2.5: uses chat-format direction encoding (single user msg, no gen prompt)
  C. Compute borderline dims (±10% of threshold)
  D. Load pre-built emotion directions_L6.npz; apply massive dim masking + re-unit
  E. Encode candidate stimuli at STEER_LAYER for pilot v3 pairwise_unit directions
     §3.3 v2.5: last token = last token of TEXT (offset_mapping, not sequence end)
  F. Run AUC gate on 60 val pairs per variable
  G. Run |cos| merge check (§3.1)
  H. Build 1000 random directions (§3.1)
  I. Save all outputs + compute SHA-256
  J. Write stage0_DONE.json

Outputs in RESULTS_DIR:
  massive_dims.json              - massive and borderline dim info
  candidate_directions.npz       - {var: (HIDDEN_DIM,)} pairwise_unit directions
  emotion_directions.npz         - (36, HIDDEN_DIM) masked+re-unit directions
  random_directions.npy          - (1000, HIDDEN_DIM) random directions
  auc_results.json               - AUC per candidate, pass/fail
  cos_check.json                 - pairwise |cos| among candidates
  stage0_env_log.json
  stage0_DONE.json               - SHA-256 of all outputs
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

# Add code dir to path so we can import common
sys.path.insert(0, str(Path(__file__).parent))
from common import (
    HIDDEN_DIM, STEER_LAYER, MASSIVE_MULT, BORDERLINE_TOL,
    AUC_GATE, COS_MERGE_THRESH, N_TRAIN, N_VAL,
    RANDOM_DIR_SEED, N_RANDOM_DIRS,
    FORMAT_PLAIN, FORMAT_CHAT,
    RESULTS_DIR,
    unit, direction_pairwise_unit, auc_score, project_masked,
    make_random_directions,
    get_env_log, write_done_marker, sha256_file,
    load_model_and_tok,
    build_direction_chat_prompt, find_text_last_token_pos,
)

OUT_DIR = RESULTS_DIR
N_CAND_VARS = 8  # U S R V G A C Ag


# ── Helpers ───────────────────────────────────────────────────────────────────

def encode_texts_at_layer(
    tok, model, texts: list[str], layer: int, batch_sz: int = 8,
) -> np.ndarray:
    """
    Plain-text: last-token hidden states at given layer. Returns (N, HIDDEN_DIM).
    Kept for backward compatibility; use encode_texts_chat_at_layer for §3.3 v2.5.
    """
    import torch
    out = []
    with torch.no_grad():
        for start in range(0, len(texts), batch_sz):
            batch = texts[start:start + batch_sz]
            enc = tok(batch, return_tensors="pt", padding=True,
                      truncation=True, max_length=256).to(model.device)
            lengths = enc["attention_mask"].sum(dim=1)
            hs = model.model(**enc, output_hidden_states=True).hidden_states[layer]
            last_h = hs[torch.arange(len(batch)), lengths - 1].float().cpu().numpy()
            out.append(last_h)
    return np.concatenate(out, axis=0)   # (N, HIDDEN_DIM)


def encode_texts_chat_at_layer(
    tok, model, texts: list[str], layer: int, batch_sz: int = 8,
) -> np.ndarray:
    """
    §3.3 v2.5 chat format: apply chat template (single user msg, no system,
    no generation prompt), read hidden state at LAST TOKEN OF TEXT ITSELF
    (not the sequence end), determined by offset_mapping correspondence.

    BPE may merge the final punctuation of a sentence with the template's
    trailing newline (e.g., '.' + '\\n' → '.\\n' in OLMo), so offset_mapping
    is used rather than raw token-sequence matching.

    Uses right-padding; last-text-token positions from individual (unpadded)
    prompts are correct for the padded batch.
    """
    import torch
    out = []
    with torch.no_grad():
        for start in range(0, len(texts), batch_sz):
            batch = texts[start:start + batch_sz]
            # Build chat prompts for each text
            chat_prompts = [
                tok.apply_chat_template(
                    [{"role": "user", "content": t}],
                    tokenize=False,
                    add_generation_prompt=False,
                )
                for t in batch
            ]
            # Find last-text-token position for each sample (via offset_mapping)
            last_positions: list[int] = []
            for text, cp in zip(batch, chat_prompts):
                last_positions.append(find_text_last_token_pos(tok, text))
            # Tokenize batch (right-padded; positions from above remain valid)
            enc = tok(
                chat_prompts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=512,
                add_special_tokens=False,  # single BOS: the chat template already writes it (Llama; no-op on OLMo)
            ).to(model.device)
            hs = model.model(**enc, output_hidden_states=True).hidden_states[layer]
            last_pos_t = torch.tensor(last_positions, dtype=torch.long, device=hs.device)
            last_h = hs[torch.arange(len(batch), device=hs.device), last_pos_t]
            out.append(last_h.float().cpu().numpy())
    return np.concatenate(out, axis=0)   # (N, HIDDEN_DIM)


def compute_massive_dims(
    all_texts: list[str],
    tok, model,
    threshold_mult: float = MASSIVE_MULT,
    borderline_tol: float = BORDERLINE_TOL,
    use_chat: bool = True,
) -> tuple[np.ndarray, dict]:
    """
    §3.1 + §3.3 v2.5: mean |last-token activation| at STEER_LAYER over all stimuli.
    Massive dims: ratio > threshold_mult.
    Borderline dims: threshold_mult ± borderline_tol.
    use_chat=True (default): encode via chat template, last token of text itself.
    Returns: (massive_dims_indices, stats_dict)
    """
    encode_fn = encode_texts_chat_at_layer if use_chat else encode_texts_at_layer
    print(f"  Encoding {len(all_texts)} texts for massive dim computation "
          f"(use_chat={use_chat}) ...")
    t0 = time.time()
    H_all = encode_fn(tok, model, all_texts, STEER_LAYER)
    print(f"  Encoded in {time.time()-t0:.1f}s. Shape: {H_all.shape}")

    mean_abs = np.abs(H_all).mean(axis=0)   # (HIDDEN_DIM,)
    median_val = float(np.median(mean_abs))
    ratios = mean_abs / (median_val + 1e-30)

    lo = threshold_mult * (1 - borderline_tol)
    hi = threshold_mult * (1 + borderline_tol)

    massive_mask    = ratios > hi
    borderline_mask = (ratios > lo) & (ratios <= hi)
    massive_dims    = np.where(massive_mask)[0]
    borderline_dims = np.where(borderline_mask)[0]

    print(f"  median mean|h|: {median_val:.4f}")
    print(f"  massive dims (>{hi:.1f}x): {massive_dims.tolist()}")
    print(f"  borderline dims ({lo:.1f}x–{hi:.1f}x): {borderline_dims.tolist()}")
    for d in massive_dims:
        print(f"    dim {int(d)}: ratio={ratios[d]:.2f}x, mean|h|={mean_abs[d]:.3f}")
    for d in borderline_dims:
        print(f"    borderline dim {int(d)}: ratio={ratios[d]:.2f}x (reported only)")

    stats = {
        "threshold_factor": threshold_mult,
        "borderline_tol": borderline_tol,
        "median_mean_abs": median_val,
        "massive_dims": massive_dims.tolist(),
        "borderline_dims": borderline_dims.tolist(),
        "massive_dim_stats": {
            str(int(d)): {
                "mean_abs": float(mean_abs[d]),
                "ratio":    float(ratios[d]),
            }
            for d in np.concatenate([massive_dims, borderline_dims])
        },
        "n_texts_used": len(all_texts),
    }
    return massive_dims, stats


def load_stimuli_texts() -> tuple[list[str], dict[str, list[list[str]]]]:
    """
    Load all candidate stimuli texts from stimuli_v3.json.
    Also load a sample of emotion direction stimuli from data files.
    Returns: (all_texts, stimuli_dict) where stimuli_dict is {var: [[hi,lo],...]}
    """
    stim_path = OUT_DIR / "stimuli_v3.json"
    if not stim_path.exists():
        raise FileNotFoundError(
            f"stimuli_v3.json not found at {stim_path}. "
            "Run extract_stimuli.py first."
        )
    stimuli: dict[str, list[list[str]]] = json.loads(stim_path.read_text())

    # Collect all candidate texts (hi and lo for all 160 pairs per var)
    cand_texts: list[str] = []
    for var in sorted(stimuli.keys()):
        for pair in stimuli[var]:
            cand_texts.append(pair[0])  # hi
            cand_texts.append(pair[1])  # lo

    # Collect emotion direction stimuli from data files (bare texts)
    emo_texts: list[str] = []
    data_root = Path("/root/aiemo/p3/data")

    # GoEmotions (for cat + sun-va directions)
    goemo_path = data_root / "goemotions" / "goemotions_single_sub400.csv"
    if goemo_path.exists():
        import csv as csv_mod
        with open(goemo_path) as f:
            rows = list(csv_mod.DictReader(f))
        # text column: typically 'text' in GoEmotions CSV
        text_col = "text" if "text" in rows[0] else list(rows[0].keys())[0]
        emo_texts.extend([r[text_col] for r in rows[:2000]])
        print(f"  GoEmotions texts: {len(rows)} (using up to 2000)")

    # EmoBank (for va_ext emobank)
    emobank_path = data_root / "emobank" / "emobank.csv"
    if emobank_path.exists():
        import csv as csv_mod
        with open(emobank_path) as f:
            rows = list(csv_mod.DictReader(f))
        # EmoBank has 'sentence' or 'text' column
        for col in ("sentence", "text"):
            if col in rows[0]:
                emo_texts.extend([r[col] for r in rows[:2000]])
                print(f"  EmoBank texts via '{col}': {len(rows)} (using up to 2000)")
                break

    # NRC-VAD unigrams (for va_ext nrc)
    nrc_path = (data_root / "nrc" /
                "NRC-VAD-Lexicon-v2.1" / "Unigrams" /
                "unigrams-NRC-VAD-Lexicon-v2.1.txt")
    if nrc_path.exists():
        words = []
        with open(nrc_path) as f:
            for line in f:
                parts = line.strip().split("\t")
                if parts:
                    words.append(parts[0])
        emo_texts.extend(words[:500])
        print(f"  NRC unigrams: {len(words)} (using up to 500)")

    # Contrasts v1 (for app directions)
    contrasts_path = Path("/root/aiemo/p3/code/contrasts_v1.json")
    if contrasts_path.exists():
        contrasts = json.loads(contrasts_path.read_text())
        for item in contrasts:
            if isinstance(item, dict):
                for key in ("hi", "lo", "high", "low"):
                    if key in item:
                        v = item[key]
                        if isinstance(v, str):
                            emo_texts.append(v)
                        elif isinstance(v, list):
                            emo_texts.extend(v)
        print(f"  Contrasts texts added from contrasts_v1.json")

    all_texts = cand_texts + emo_texts
    print(f"  Total texts for massive dim computation: {len(all_texts)} "
          f"(candidate: {len(cand_texts)}, emotion: {len(emo_texts)})")
    return all_texts, stimuli


def build_candidate_directions(
    stimuli: dict[str, list[list[str]]],
    massive_dims: np.ndarray,
    tok, model,
    use_chat: bool = True,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """
    For each of 8 candidate variables: encode TRAIN (first N_TRAIN) and
    VAL (last N_VAL) pairs; build pairwise_unit direction; validate AUC on val.
    §3.3 v2.5: use_chat=True (default) uses chat-format direction encoding
    (candidate stimuli from pilot1_2_v3.py / v5 run, same stimuli as §3.3 specifies).
    Returns: (dirs_pu, h_train) where dirs_pu = {var: (HIDDEN_DIM,)}
    """
    encode_fn = encode_texts_chat_at_layer if use_chat else encode_texts_at_layer
    dirs_pu: dict[str, np.ndarray] = {}
    h_train_dict: dict[str, tuple] = {}

    cand_vars = sorted(stimuli.keys())   # U S R V G A C Ag (8 vars)

    for var in cand_vars:
        pairs = stimuli[var]
        n_total = len(pairs)
        # train = first N_TRAIN, val = last N_VAL
        # pilot v3 convention: TRAIN_PAIRS uses first N_TRAIN, VAL_PAIRS last N_VAL
        train_pairs = pairs[:N_TRAIN]
        val_pairs   = pairs[n_total - N_VAL:]
        assert len(train_pairs) == N_TRAIN, f"{var}: {len(train_pairs)} != {N_TRAIN}"
        assert len(val_pairs)   == N_VAL,   f"{var}: {len(val_pairs)} != {N_VAL}"

        # Encode training pairs
        hi_texts  = [p[0] for p in train_pairs]
        lo_texts  = [p[1] for p in train_pairs]
        all_tr    = hi_texts + lo_texts
        print(f"  {var}: encoding {len(all_tr)} training texts (use_chat={use_chat}) ...")
        H_all_tr  = encode_fn(tok, model, all_tr, STEER_LAYER)
        H_hi = H_all_tr[:N_TRAIN]
        H_lo = H_all_tr[N_TRAIN:]
        h_train_dict[var] = (H_hi, H_lo)

        # Build pairwise_unit direction
        d_pu = direction_pairwise_unit(H_hi, H_lo, massive_dims, n=N_TRAIN)
        dirs_pu[var] = d_pu

        # Validate on val pairs
        hi_v = [p[0] for p in val_pairs]
        lo_v = [p[1] for p in val_pairs]
        H_val_all = encode_fn(tok, model, hi_v + lo_v, STEER_LAYER)
        H_hi_v = H_val_all[:N_VAL]
        H_lo_v = H_val_all[N_VAL:]
        proj_hi = project_masked(H_hi_v, d_pu, massive_dims)
        proj_lo = project_masked(H_lo_v, d_pu, massive_dims)
        auc_val = auc_score(proj_hi, proj_lo)
        print(f"  {var}: AUC={auc_val:.3f} {'PASS' if auc_val >= AUC_GATE else 'FAIL'}")
        dirs_pu[var + "_auc"] = float(auc_val)   # store temporarily

    return dirs_pu, h_train_dict


N_EMO_DIRS_EXPECTED = 36        # §6: must equal exactly 36 for P4 to run
EMO_DIR_GROUPS     = {"va_sun", "cat", "va_ext", "app"}  # target groups

def load_emotion_directions(
    massive_dims: np.ndarray,
    emo_dir: "Path | None" = None,
    layer: int = 6,
) -> np.ndarray:
    """
    Load assembled emotion directions from p3k_directions.py output.
    Filter to groups in {va_sun, cat, va_ext, app} (exactly 36 expected).
    Stop with sys.exit(1) if count != 36 (prereg §6; PI item 6).
    Apply massive dim masking and re-unit-normalize.
    Returns (n_dirs, HIDDEN_DIM) float64 array, names list, groups list.
    """
    # Resolve assembled file path
    search_dir = emo_dir if emo_dir is not None else OUT_DIR
    dirs_path = search_dir / f"directions_L{layer}.npz"
    if not dirs_path.exists():
        # Fallback: check OUT_DIR directly
        dirs_path = OUT_DIR / f"directions_L{layer}.npz"
    if not dirs_path.exists():
        raise FileNotFoundError(
            f"Emotion directions not found: {dirs_path}\n"
            "Run launch_stage0.sh steps 1–6 (p3k_directions.py pipeline) first."
        )
    d = np.load(dirs_path, allow_pickle=True)
    D_all = d["D"].astype(np.float64)   # (n_total, HIDDEN_DIM)
    names_all  = d["names"].tolist()
    groups_all = d["groups"].tolist()
    print(f"  Loaded {len(D_all)} total directions from {dirs_path}")
    print(f"  All groups: {sorted(set(groups_all))}")

    # §6 / PI item 6: filter to target emotion groups
    keep_idx = [i for i, g in enumerate(groups_all) if g in EMO_DIR_GROUPS]
    n_kept = len(keep_idx)
    print(f"  Directions in target groups {sorted(EMO_DIR_GROUPS)}: {n_kept}")

    if n_kept != N_EMO_DIRS_EXPECTED:
        print(
            f"ERROR: Expected exactly {N_EMO_DIRS_EXPECTED} emotion directions "
            f"(groups: {sorted(EMO_DIR_GROUPS)}), but found {n_kept}.\n"
            f"  Groups present: {sorted(set(groups_all))}\n"
            f"  Count per group: "
            + str({g: groups_all.count(g) for g in sorted(set(groups_all))}),
            file=sys.stderr,
        )
        print(
            "Stopping (prereg §6): run will not proceed with wrong N_EMO_DIRS. "
            "Check the assembly step or the prereg and correct before re-running.",
            file=sys.stderr,
        )
        sys.exit(1)

    D_raw  = D_all[keep_idx]
    names  = [names_all[i]  for i in keep_idx]
    groups = [groups_all[i] for i in keep_idx]
    print(f"  Retained {len(D_raw)} directions: {names[:6]} ...")

    if D_raw.shape[1] != HIDDEN_DIM:
        raise ValueError(
            f"Emotion direction hidden dim {D_raw.shape[1]} != {HIDDEN_DIM}. "
            "Were directions built with the wrong model?"
        )
    # Apply massive dim masking and re-unit-normalize
    D_raw[:, massive_dims] = 0.0
    norms = np.linalg.norm(D_raw, axis=1, keepdims=True)
    norms[norms < 1e-10] = 1.0
    D = D_raw / norms
    print(f"  Emotion directions: {D.shape} (massive dims zeroed, re-unit)")
    return D, names, groups


def cos_check(
    dirs_pu: dict[str, np.ndarray],
    auc_results: dict[str, dict],
) -> dict:
    """
    §3.1 merge check: compute pairwise |cos| among passed candidate directions.
    Flag pairs with |cos| >= COS_MERGE_THRESH.
    """
    passed_vars = [v for v, r in auc_results.items() if r["pass"]]
    result = {
        "merge_threshold": COS_MERGE_THRESH,
        "passed_vars": passed_vars,
        "pairs": {},
        "merge_required": [],
    }
    for i, vi in enumerate(passed_vars):
        for j, vj in enumerate(passed_vars):
            if j <= i:
                continue
            di = dirs_pu[vi]
            dj = dirs_pu[vj]
            cos = float(np.dot(di, dj))
            abs_cos = abs(cos)
            pair_key = f"{vi}-{vj}"
            result["pairs"][pair_key] = {"cos": round(cos, 4), "abs_cos": round(abs_cos, 4)}
            if abs_cos >= COS_MERGE_THRESH:
                result["merge_required"].append(pair_key)
                print(f"  [MERGE] |cos|({vi},{vj}) = {abs_cos:.3f} >= {COS_MERGE_THRESH} → merge required")
    if not result["merge_required"]:
        print(f"  cos check: no merges required (max |cos| = "
              f"{max((v['abs_cos'] for v in result['pairs'].values()), default=0.0):.3f})")
    return result


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    import os
    parser = argparse.ArgumentParser(description="Stage 0: direction preparation for Llama P4 main run")
    parser.add_argument("--format", default=FORMAT_CHAT,
                        choices=[FORMAT_PLAIN, FORMAT_CHAT],
                        help="Direction encoding format (default: chat; §3.3 v2.5)")
    parser.add_argument("--dry-run", action="store_true",
                        help="Check prerequisites and exit without running GPU code")
    parser.add_argument("--emo-dir", default=None,
                        help="Directory containing assembled directions_L<layer>.npz "
                             "(default: RESULTS_DIR)")
    parser.add_argument("--layer", type=int, default=6,
                        help="Transformer layer used for emotion directions (default: 6)")
    args = parser.parse_args()
    emo_dir = Path(args.emo_dir) if args.emo_dir else None

    # CUDA_VISIBLE_DEVICES must be set by launch script
    if not args.dry_run:
        assert "CUDA_VISIBLE_DEVICES" in os.environ, \
            "CUDA_VISIBLE_DEVICES must be set before running stage0_prep.py"

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # --- Check prerequisites ---
    stim_path = OUT_DIR / "stimuli_v3.json"
    _candidate_emo_dir = emo_dir if emo_dir else OUT_DIR
    dirs_path = _candidate_emo_dir / f"directions_L{args.layer}.npz"
    # Also check fallback
    if not dirs_path.exists():
        dirs_path = OUT_DIR / f"directions_L{args.layer}.npz"
    if not stim_path.exists():
        print(f"[ERROR] stimuli_v3.json not found: {stim_path}")
        print("  Run: python extract_stimuli.py --out <path>")
        sys.exit(1)
    if not dirs_path.exists():
        print(f"[ERROR] directions_L{args.layer}.npz not found: {dirs_path}")
        print("  Run launch_stage0.sh steps 1–6 (p3k_directions.py pipeline)")
        sys.exit(1)
    if args.dry_run:
        print("[DRY-RUN] Prerequisites OK. Exiting without GPU code.")
        return

    t_start = time.time()
    print(f"\n{'='*60}")
    print("Stage 0: Llama-3.1 P4 main run direction preparation")
    print(f"FORMAT={args.format}  RESULTS_DIR={OUT_DIR}")
    print(f"{'='*60}\n")

    # --- Load stimuli texts ---
    all_texts, stimuli = load_stimuli_texts()

    # --- Load model ---
    tok, model = load_model_and_tok()

    use_chat = (args.format == FORMAT_CHAT)
    print(f"Direction encoding: {'chat (§3.3 v2.5)' if use_chat else 'plain'}\n")

    # --- Compute massive dims ---
    print("\n[A] Computing massive dims ...")
    massive_dims, massive_stats = compute_massive_dims(
        all_texts, tok, model, use_chat=use_chat)
    (OUT_DIR / "massive_dims.json").write_text(
        json.dumps(massive_stats, indent=2))
    print(f"  Saved: {OUT_DIR}/massive_dims.json")

    # --- Load + mask emotion directions ---
    print("\n[B] Loading emotion directions ...")
    D_emo, emo_names, emo_groups = load_emotion_directions(
        massive_dims, emo_dir=emo_dir, layer=args.layer)
    np.save(str(OUT_DIR / "emotion_directions.npy"), D_emo.astype(np.float32))
    (OUT_DIR / "emotion_names.json").write_text(
        json.dumps({"names": emo_names, "groups": emo_groups}, indent=2))
    print(f"  Saved emotion_directions.npy ({D_emo.shape})")

    # --- Build candidate directions ---
    # §3.3 v2.5: stimuli from pilot1_2_v3.py (v5 run); chat encoding
    print("\n[C] Building candidate directions (pilot1_2_v3.py / v5 stimuli, pairwise_unit) ...")
    dirs_pu_raw, _ = build_candidate_directions(
        stimuli, massive_dims, tok, model, use_chat=use_chat)

    # Separate AUC values from direction arrays
    auc_results: dict[str, dict] = {}
    dirs_pu: dict[str, np.ndarray] = {}
    passed_vars: list[str] = []
    for var in sorted(stimuli.keys()):
        auc_val = dirs_pu_raw.pop(var + "_auc")
        dirs_pu[var] = dirs_pu_raw[var]
        passed = auc_val >= AUC_GATE
        auc_results[var] = {"auc": float(auc_val), "pass": passed,
                             "gate": AUC_GATE}
        if not passed:
            print(f"  [AUC FAIL] {var}: AUC={auc_val:.3f} < {AUC_GATE} → excluded from naming")
        else:
            passed_vars.append(var)

    (OUT_DIR / "auc_results.json").write_text(
        json.dumps(auc_results, indent=2))
    print(f"\n  AUC gate: {len(passed_vars)}/{len(dirs_pu)} passed")

    # Save candidate directions as NPZ
    save_dict: dict[str, Any] = {
        var: dirs_pu[var].astype(np.float32) for var in dirs_pu
    }
    save_dict["names"] = np.array(list(dirs_pu.keys()))
    np.savez(str(OUT_DIR / "candidate_directions.npz"), **save_dict)
    print(f"  Saved candidate_directions.npz")

    # --- cos merge check ---
    print("\n[D] Running |cos| merge check ...")
    cos_result = cos_check(dirs_pu, auc_results)
    (OUT_DIR / "cos_check.json").write_text(json.dumps(cos_result, indent=2))
    print(f"  Saved cos_check.json")

    if cos_result["merge_required"]:
        print("\n  [WARNING] Merge required for pairs: "
              + str(cos_result["merge_required"]))
        print("  Prereg §3.1 requires merging these; PI review needed.")
        # Note: merging logic not implemented here; PI will decide.

    # --- Build random directions ---
    print("\n[E] Building 1000 random directions ...")
    R_dirs = make_random_directions(N_RANDOM_DIRS, HIDDEN_DIM, massive_dims, RANDOM_DIR_SEED)
    np.save(str(OUT_DIR / "random_directions.npy"), R_dirs.astype(np.float32))
    print(f"  Saved random_directions.npy ({R_dirs.shape})")

    # --- Env log ---
    env = get_env_log("stage0", {
        "format": args.format,
        "direction_encoding": "chat_last_text_token" if use_chat else "plain_last_seq_token",
        "stimuli_source": "pilot1_2_v3.py (v5 run: stimuli_v3.json)",
        "massive_dims": massive_dims.tolist(),
        "n_emotion_dirs": len(D_emo),
        "n_cand_dirs": len(dirs_pu),
        "n_random_dirs": N_RANDOM_DIRS,
        "random_dir_seed": RANDOM_DIR_SEED,
        "auc_gate": AUC_GATE,
        "cos_merge_thresh": COS_MERGE_THRESH,
        "passed_vars": passed_vars,
    })
    (OUT_DIR / "stage0_env_log.json").write_text(json.dumps(env, indent=2))

    # --- DONE marker ---
    output_files = [
        "massive_dims.json",
        "emotion_directions.npy",
        "emotion_names.json",
        "candidate_directions.npz",
        "auc_results.json",
        "cos_check.json",
        "random_directions.npy",
        "stage0_env_log.json",
    ]
    files_hashes = {f: sha256_file(OUT_DIR / f) for f in output_files}
    write_done_marker(OUT_DIR, "stage0", files_hashes)

    print(f"\n{'='*60}")
    print(f"Stage 0 complete in {time.time()-t_start:.1f}s")
    print(f"Results: {OUT_DIR}")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()
