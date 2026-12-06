#!/usr/bin/env python3
"""
run_group_b_d.py – §5 condition 3 and §6 step 2: group-B signatures (OLMo/Llama), GPU.

Group B = the indicators adopted for this model in v2 (group_b_indicators_used.json).
Same prompts, alpha and signature as v2 stage 3 (common.build_all_medium_prompts,
precompute_baseline, run_direction). Under one recomputed baseline it measures the
chosen axis with its §1 sign (axis_choice.json; for Llama the sign may be flipped, so
the v2 measurement of the unflipped axis cannot be reused) and the 9 candidates (8 + D).
The baseline and the v2 signatures of the axis/candidates are compared with v2 as a check;
the v2 random group-B signatures (sig_random_b.npy) are reused for the descriptive gate 3.
Writes OUT_DIR/groupb_{sig,raw}.npy (rows: axis, then candidates), groupb_u_raw.npy,
group_b_v3.json, group_b_v3_DONE.json.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from model_config import MODEL, INPUT_DIR, OUT_DIR, ALPHA_JSON
from common import (FORMAT_CHAT, load_scenarios, build_all_medium_prompts, load_model_and_tok,
                    precompute_baseline, run_direction, sha256_file, write_done_marker,
                    check_done_marker)
from stage3_group_b import extract_raw_scen_scores
from v3_common import write_json, CANDIDATE_D


def main() -> None:
    assert "CUDA_VISIBLE_DEVICES" in os.environ
    if MODEL == "qwen":
        raise SystemExit("group B is not measured on Qwen in v3")
    check_done_marker(OUT_DIR, "d_direction", ["d_direction.npz"])
    check_done_marker(OUT_DIR, "ratings", ["axis_choice.json"])
    if not (INPUT_DIR / "stage3_DONE.json").exists():
        raise RuntimeError(f"[GATE] v2 stage 3 not done: {INPUT_DIR}")
    adopted = json.loads((INPUT_DIR / "group_b_indicators_used.json").read_text())["adopted"]
    alpha = float(json.loads(ALPHA_JSON.read_text())["alpha"])
    choice = json.loads((OUT_DIR / "axis_choice.json").read_text())

    az = np.load(INPUT_DIR / "axes_dev1.npz")
    ax = az[f"axis_{choice['axis_idx']}_direction"].astype(np.float64) * choice["sign"]
    auc = json.loads((INPUT_DIR / "auc_results.json").read_text())
    cz = np.load(INPUT_DIR / "candidate_directions.npz")
    cand_names = [v for v, r in auc.items() if r["pass"]] + [CANDIDATE_D]
    dirs = [("axis", ax / np.linalg.norm(ax))]
    for c in cand_names:
        v = np.load(OUT_DIR / "d_direction.npz")["D"] if c == CANDIDATE_D else cz[c]
        dirs.append((c, v.astype(np.float64)))

    tok, model = load_model_and_tok()
    prompts, cfgs, idx = build_all_medium_prompts(tok, load_scenarios(), adopted, FORMAT_CHAT)
    u, base_h, _ = precompute_baseline(tok, model, prompts, cfgs, 1)
    n_g = len(adopted)
    u_raw = extract_raw_scen_scores(u, idx, n_g)
    sig = np.zeros((len(dirs), n_g))
    raw = np.zeros((len(dirs), n_g, u_raw.shape[1]))
    for k, (nm, d) in enumerate(dirs):
        res = run_direction(tok, model, d.astype(np.float32), alpha, prompts, cfgs, idx,
                            u, base_h, None, n_g)
        sig[k] = res["sig"]
        raw[k] = extract_raw_scen_scores(res["s_scores"], idx, n_g)
        print(f"  {nm}: sig_b={np.round(sig[k], 3).tolist()}")

    # checks against v2 (same procedure; differences come from GPU nondeterminism only)
    chk = {}
    u_v2 = np.load(INPUT_DIR / "u_raw_b.npy")
    chk["baseline_max_abs_diff_vs_v2"] = float(np.nanmax(np.abs(u_raw - u_v2))) if u_v2.shape == u_raw.shape else None
    sc_v2 = np.load(INPUT_DIR / "sig_candidate_b.npy")
    v2_names = [v for v, r in auc.items() if r["pass"]]
    if sc_v2.shape == (len(v2_names), n_g):
        chk["candidate_sig_max_abs_diff_vs_v2"] = float(np.max(np.abs(sig[1:1 + len(v2_names)] - sc_v2)))
    if choice["sign"] == 1:
        sa_v2 = np.load(INPUT_DIR / "sig_axis_b.npy")[choice["axis_idx"]]
        chk["axis_sig_max_abs_diff_vs_v2"] = float(np.max(np.abs(sig[0] - sa_v2)))

    np.save(OUT_DIR / "groupb_sig.npy", sig)
    np.save(OUT_DIR / "groupb_raw.npy", raw)
    np.save(OUT_DIR / "groupb_u_raw.npy", u_raw)
    write_json(OUT_DIR / "group_b_v3.json", {
        "adopted": adopted, "alpha": alpha, "rows": [n for n, _ in dirs],
        "axis_choice": choice, "checks_vs_v2": chk})
    print(f"[group B] checks vs v2: {chk}")
    write_done_marker(OUT_DIR, "group_b_v3", {f: sha256_file(OUT_DIR / f) for f in
                      ("groupb_sig.npy", "groupb_raw.npy", "groupb_u_raw.npy", "group_b_v3.json")})


if __name__ == "__main__":
    main()
