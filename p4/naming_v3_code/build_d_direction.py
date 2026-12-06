#!/usr/bin/env python3
"""
build_d_direction.py – §2: the control candidate D (generic desirability), GPU.

Same construction and validity gate as the eight v2 candidates (stage0_prep.
build_candidate_directions: chat encoding, last text token, massive dims zeroed,
pairwise_unit on the first 100 pairs, AUC ≥ .70 on the last 60 pairs).
Massive dims are the model's stage-0 ones (INPUT_DIR/massive_dims.json).

Writes OUT_DIR/d_direction.npz (D, unit vector), d_direction.json (AUC, pass, cos with
every v2 candidate, stimuli sha256) and the marker d_direction_DONE.json.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from model_config import MODEL, INPUT_DIR, OUT_DIR
from common import (AUC_GATE, N_TRAIN, N_VAL, load_model_and_tok, sha256_file,
                    write_done_marker, get_env_log)
from v3_common import D_STIMULI_PATH, CANDIDATE_D, write_json


def main() -> None:
    assert "CUDA_VISIBLE_DEVICES" in os.environ
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if not (INPUT_DIR / "stage0_DONE.json").exists():
        raise RuntimeError(f"[GATE] stage 0 not done for {MODEL}: {INPUT_DIR}")
    if not D_STIMULI_PATH.exists():
        raise FileNotFoundError(f"D stimuli not found: {D_STIMULI_PATH}")
    pairs = json.loads(D_STIMULI_PATH.read_text())[CANDIDATE_D]
    if len(pairs) != N_TRAIN + N_VAL:
        raise ValueError(f"D needs {N_TRAIN + N_VAL} pairs, got {len(pairs)}")

    massive = np.array(json.loads((INPUT_DIR / "massive_dims.json").read_text())["massive_dims"],
                       dtype=np.int64)
    from stage0_prep import build_candidate_directions
    tok, model = load_model_and_tok()
    dirs, _ = build_candidate_directions({CANDIDATE_D: pairs}, massive, tok, model, use_chat=True)
    auc = float(dirs.pop(CANDIDATE_D + "_auc"))
    d = dirs[CANDIDATE_D].astype(np.float64)
    d /= np.linalg.norm(d)

    cz = np.load(INPUT_DIR / "candidate_directions.npz")
    names = [str(n) for n in cz["names"]]
    cos = {}
    for n in names:
        v = cz[n].astype(np.float64)
        cos[n] = round(float(d @ v / np.linalg.norm(v)), 4)
    print(f"[D] AUC={auc:.3f} ({'PASS' if auc >= AUC_GATE else 'FAIL'})  cos(D,V)={cos.get('V')}")

    np.savez(OUT_DIR / "d_direction.npz", D=d.astype(np.float32))
    write_json(OUT_DIR / "d_direction.json", {
        "model": MODEL, "auc_val": auc, "auc_gate": AUC_GATE, "pass": auc >= AUC_GATE,
        "cos_with_candidates": cos, "massive_dims": massive.tolist(),
        "stimuli_path": str(D_STIMULI_PATH), "stimuli_sha256": sha256_file(D_STIMULI_PATH),
    })
    write_json(OUT_DIR / "d_direction_env_log.json", get_env_log("d_direction"))
    write_done_marker(OUT_DIR, "d_direction",
                      {f: sha256_file(OUT_DIR / f) for f in ("d_direction.npz", "d_direction.json")})


if __name__ == "__main__":
    main()
