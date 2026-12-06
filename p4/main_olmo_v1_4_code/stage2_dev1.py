#!/usr/bin/env python3
"""
stage2_dev1.py – prereg v2.8 deviation 1: axis extraction from the saved stage-2
group-A signatures with correlation-based parallel analysis (sequential stopping).
CPU only; no model is loaded and no direction is steered.

Reads (stage 2 outputs, unchanged):  sig_emotion_a.npy, sig_random_a.npy,
  emotion_directions.npy, emotion_names.json, massive_dims.json, group_a_indicators_used.json
Writes (new files; the §5 outputs axes.npz / axes_meta.json / pca_result_a.json are kept):
  pca_result_a_dev1.json, axes_dev1.npz, axes_meta_dev1.json, stage2_dev1_DONE.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from common import (
    RESULTS_DIR, pca_parallel_analysis_corr, extract_axes,
    check_done_marker, write_done_marker, sha256_file,
)

OUT_DIR = RESULTS_DIR


def main() -> None:
    check_done_marker(OUT_DIR, "stage2", ["sig_emotion_a.npy", "sig_random_a.npy"])
    sig_emo_a = np.load(str(OUT_DIR / "sig_emotion_a.npy")).astype(np.float64)
    sig_rand_a = np.load(str(OUT_DIR / "sig_random_a.npy")).astype(np.float64)
    D_emo = np.load(str(OUT_DIR / "emotion_directions.npy")).astype(np.float64)
    names = json.loads((OUT_DIR / "emotion_names.json").read_text())
    emo_names, emo_groups = names["names"], names["groups"]
    massive_dims = np.array(json.loads((OUT_DIR / "massive_dims.json").read_text())["massive_dims"],
                            dtype=np.int64)
    group_a = json.loads((OUT_DIR / "group_a_indicators_used.json").read_text())["adopted"]
    assert sig_emo_a.shape == (len(emo_names), len(group_a)), sig_emo_a.shape

    pca = pca_parallel_analysis_corr(sig_emo_a, sig_rand_a, group_a)
    n_ret = pca["n_retained"]
    print(f"Eigenvalues: {[round(v, 3) for v in pca['eigenvalues']]}")
    print(f"PA 95th:     {[round(v, 3) for v in pca['pa_95th']]}")
    print(f"n_retained:  {n_ret}  (sequential stopping)")
    pca_json = {k: v for k, v in pca.items() if not isinstance(v, np.ndarray)}
    (OUT_DIR / "pca_result_a_dev1.json").write_text(json.dumps(pca_json, indent=2))

    axes = extract_axes(pca, D_emo, massive_dims)
    np.savez(str(OUT_DIR / "axes_dev1.npz"),
             n_retained=np.array([n_ret]),
             **{f"axis_{i}_direction": np.array(a["direction"], dtype=np.float32)
                for i, a in enumerate(axes)})
    meta = []
    for i, a in enumerate(axes):
        meta.append({
            "axis_idx": i,
            "dominant_emo_idx": a["dominant_emo_idx"],
            "dominant_emo_name": emo_names[a["dominant_emo_idx"]],
            "dominant_emo_group": emo_groups[a["dominant_emo_idx"]],
            "dominant_emo_projection": round(a["dominant_emo_projection"], 4),
            "loadings": {k: round(v, 4) for k, v in a["loadings"].items()},
            "pc_scores_on_36": [round(v, 4) for v in a["pc_scores"]],
        })
        print(f"Axis {i}: dominant={meta[-1]['dominant_emo_name']} loadings={meta[-1]['loadings']}")
    (OUT_DIR / "axes_meta_dev1.json").write_text(json.dumps({
        "method": pca["method"], "n_retained": n_ret, "group_a_indicators": group_a,
        "pct_explained": [round(p, 2) for p in pca["pct_explained"]], "axes": meta,
    }, indent=2))
    write_done_marker(OUT_DIR, "stage2_dev1",
                      {f: sha256_file(OUT_DIR / f) for f in
                       ("pca_result_a_dev1.json", "axes_dev1.npz", "axes_meta_dev1.json")})
    print("STOP: publish the sha256 of axes_dev1.npz before stage 3.")


if __name__ == "__main__":
    main()
