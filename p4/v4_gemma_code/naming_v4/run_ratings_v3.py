#!/usr/bin/env python3
"""
run_ratings_v3.py – §3 rating measurements, GPU (naming_v4 copy; v4 change: for gemma the
axes-publication gate is replaced by recording the axes_dev1.npz sha256, see NOTE.md).

32 ratings (29 emotion + 3 non-emotional) × 152 scenarios = 4,864 rating prompts,
chat format, same prompt builder and score as v2 §6.1 (common.build_prompt,
common.run_batch). Directions, all steered with +alpha (v6 rule) at STEER_LAYER:
  named  : 8 v2 candidates (stage-0 AUC pass) + D, the axis (OLMo/Llama), 36 emotion dirs
  random : the 1,000 stage-0 random directions
Per direction and prompt it stores: steered score, KL(unsteered ‖ steered) of the full
next-token distribution, norm of the final-layer last-token change, and the total
probability of emotion-word tokens (emotion_words_p3k.txt) – the last three feed the
§6 robustness analyses only.

Checkpoint/resume: the random loop saves every CKPT_EVERY directions
(random_*.npy + random_progress.json) and resumes from there; the baseline is
recomputed on resume and compared with the saved one.

Outputs (OUT_DIR): ratings_meta.json, baseline_scores.npy, baseline_emass.npy,
named_{scores,kl,fnorm,emass}.npy (n_named, 4864), named_names.json,
random_{scores,kl,fnorm,emass}.npy (1000, 4864), axis_choice.json, ratings_DONE.json
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from model_config import MODEL, INPUT_DIR, OUT_DIR, ALPHA_JSON, N_FINAL_LAYER
from common import (BATCH_SZ, FORMAT_CHAT, N_RANDOM_DIRS, build_prompt, run_batch,
                    precompute_baseline, build_bidi_rating_types, RATING_ANSWER_TOKENS,
                    load_model_and_tok, sha256_file, write_done_marker, check_done_marker,
                    get_env_log)
from common import build_all_rating_prompts
from v3_common import (NONEMO_QUESTIONS, v3_rating_types, CANDIDATE_D, write_json,
                       select_axis)

CKPT_EVERY = 20
EMO_WORDS_FILE = Path(__file__).resolve().parent / "emotion_words_p3k.txt"


def build_v3_prompts(tok, scen: list[dict], rating_types: list) -> tuple[list, list]:
    """Rating-major layout: [all scenarios for rating 0, all for rating 1, ...].
    The 29 emotion ratings use the v2 builder unchanged; the 3 non-emotional ratings
    use the same cfg structure with the draft's question text."""
    emo_types = [rt for rt in rating_types if rt[0] != "nonemo"]
    prompts, cfgs, _ = build_all_rating_prompts(tok, scen, emo_types, FORMAT_CHAT)
    for rt in rating_types:
        if rt[0] != "nonemo":
            continue
        cfg = {"question": NONEMO_QUESTIONS[rt[1]], "answer_tokens": RATING_ANSWER_TOKENS,
               "score_type": "expected", "candidate": None}
        for s in scen:
            prompts.append(build_prompt(tok, s["context"], cfg, FORMAT_CHAT))
            cfgs.append(cfg)
    return prompts, cfgs


def emotion_token_ids(tok) -> list[int]:
    """First sub-token of each emotion word, with and without a leading space."""
    words = [w.strip() for w in EMO_WORDS_FILE.read_text().splitlines() if w.strip()]
    ids: set[int] = set()
    for w in words:
        for form in (w, " " + w, w.capitalize(), " " + w.capitalize()):
            t = tok(form, add_special_tokens=False)["input_ids"]
            if t:
                ids.add(int(t[0]))
    digits = {tok(f"Answer: {d}", add_special_tokens=False)["input_ids"][-1] for d in "123456789"}
    return sorted(ids - set(digits))


def logprobs_inplace(u_logits: np.ndarray, chunk: int = 256) -> np.ndarray:
    import torch
    for s in range(0, len(u_logits), chunk):
        t = torch.from_numpy(u_logits[s:s + chunk])
        u_logits[s:s + chunk] = torch.log_softmax(t, dim=-1).numpy()
    return u_logits


def run_direction_v3(tok, model, d: np.ndarray, alpha: float, prompts: list, cfgs: list,
                     u_logp, base_h: np.ndarray, emo_ids: list[int]) -> dict:
    """u_logp: (n, vocab) unsteered log-probs, np.ndarray or torch tensor.
    KL and emotion mass are computed on u_logp's device (v3 deviation 1: GPU, for speed;
    same formulas as before, float32)."""
    import torch
    vec = torch.tensor(d, dtype=torch.bfloat16).unsqueeze(0).unsqueeze(0)
    n = len(prompts)
    out = {k: np.full(n, np.nan, dtype=np.float32) for k in ("scores", "kl", "fnorm", "emass")}
    if not torch.is_tensor(u_logp):
        u_logp = torch.from_numpy(u_logp)
    dev = u_logp.device
    eids = torch.tensor(emo_ids, dtype=torch.long, device=dev)
    for start in range(0, n, BATCH_SZ):
        bp, bc = prompts[start:start + BATCH_SZ], cfgs[start:start + BATCH_SZ]
        res = run_batch(tok, model, bp, bc, steer_vec=vec, alpha=alpha,
                        capture_logits=True, capture_final_h=True,
                        final_layer_idx=N_FINAL_LAYER)
        sl = slice(start, start + len(bp))
        out["scores"][sl] = np.asarray(res["scores"], dtype=np.float32)
        s_lp = torch.log_softmax(res["logits_last"].to(dev).float(), dim=-1)
        u_lp = u_logp[sl].float()
        out["kl"][sl] = (u_lp.exp() * (u_lp - s_lp)).sum(-1).cpu().numpy()
        out["emass"][sl] = s_lp.exp()[:, eids].sum(-1).cpu().numpy()
        out["fnorm"][sl] = np.linalg.norm(res["final_h_last"].numpy() - base_h[sl], axis=1)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-resume", action="store_true")
    args = ap.parse_args()
    assert "CUDA_VISIBLE_DEVICES" in os.environ
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # ── gates ──
    check_done_marker(OUT_DIR, "scenarios_v3", ["scenarios_v3_152.json"])
    check_done_marker(OUT_DIR, "d_direction", ["d_direction.npz", "d_direction.json"])
    if not (INPUT_DIR / "stage0_DONE.json").exists():
        raise RuntimeError(f"[GATE] stage 0 not done: {INPUT_DIR}")
    if MODEL == "gemma":
        # v4: the axis rule is fixed in advance (select_axis: argmax |cos(axis, sun_V)|,
        # sign cos > 0), so no publication stop; the axes sha256 is recorded instead.
        ax_sha = sha256_file(INPUT_DIR / "axes_dev1.npz")
        print(f"[axes] {INPUT_DIR / 'axes_dev1.npz'} sha256={ax_sha}")
        prev_sha_f = OUT_DIR / "axes_dev1_sha256_v4.json"
        if prev_sha_f.exists() and not args.no_resume:
            if json.loads(prev_sha_f.read_text())["sha256"] != ax_sha:
                raise RuntimeError("axes_dev1.npz changed since the first v4 ratings run; inspect")
        else:
            write_json(prev_sha_f, {"path": str(INPUT_DIR / "axes_dev1.npz"), "sha256": ax_sha})
    elif MODEL != "qwen":
        # the axes must have been published before (v2 §6.1); same check as v2 stage 3
        pub = INPUT_DIR / "axes_published_dev1.txt"
        lines = [l.strip() for l in pub.read_text().splitlines() if l.strip()]
        if (len(lines) < 2 or not re.fullmatch(r"[0-9a-f]{40}", lines[0])
                or not re.fullmatch(r"[0-9a-f]{64}", lines[1])):
            raise RuntimeError(f"[GATE] {pub} must hold the commit hash and the axes sha256.")
        if sha256_file(INPUT_DIR / "axes_dev1.npz") != lines[1]:
            raise RuntimeError("[GATE] axes_dev1.npz sha256 differs from the published value.")

    scen = json.loads((OUT_DIR / "scenarios_v3_152.json").read_text())["scenarios"]
    names_j = json.loads((INPUT_DIR / "emotion_names.json").read_text())
    emo_names, emo_groups = names_j["names"], names_j["groups"]
    rating_types = v3_rating_types(build_bidi_rating_types(emo_names, emo_groups))
    alpha = float(json.loads(ALPHA_JSON.read_text())["alpha"])

    # ── directions ──
    auc = json.loads((INPUT_DIR / "auc_results.json").read_text())
    cz = np.load(INPUT_DIR / "candidate_directions.npz")
    cand_names = [v for v, r in auc.items() if r["pass"]]          # v2 order
    named = {c: cz[c].astype(np.float32) for c in cand_names}
    named[CANDIDATE_D] = np.load(OUT_DIR / "d_direction.npz")["D"].astype(np.float32)
    cand_names = cand_names + [CANDIDATE_D]
    D_emo = np.load(INPUT_DIR / "emotion_directions.npy").astype(np.float32)
    axis_choice = None
    if MODEL != "qwen":
        az = np.load(INPUT_DIR / "axes_dev1.npz")
        meta = json.loads((INPUT_DIR / "axes_meta_dev1.json").read_text())
        axis_choice = select_axis(MODEL, az, meta, D_emo, emo_names)
        ax = az[f"axis_{axis_choice['axis_idx']}_direction"].astype(np.float64) * axis_choice["sign"]
        named["axis"] = (ax / np.linalg.norm(ax)).astype(np.float32)
        prev_ac_f = OUT_DIR / "axis_choice.json"
        if prev_ac_f.exists() and not args.no_resume:
            prev_ac = json.loads(prev_ac_f.read_text())
            if (prev_ac["axis_idx"], prev_ac["sign"]) != (axis_choice["axis_idx"], axis_choice["sign"]):
                raise RuntimeError("axis_choice changed on resume; inspect before rerunning with --no-resume")
        write_json(prev_ac_f, axis_choice)
    for i, en in enumerate(emo_names):
        named[f"emo:{en}"] = D_emo[i]
    named_names = list(named.keys())
    R_dirs = np.load(INPUT_DIR / "random_directions.npy").astype(np.float32)
    assert R_dirs.shape[0] == N_RANDOM_DIRS

    # ── model, prompts, baseline ──
    tok, model = load_model_and_tok()
    prompts, cfgs = build_v3_prompts(tok, scen, rating_types)
    n_p = len(prompts)
    assert n_p == len(rating_types) * len(scen) == 32 * 152, n_p
    emo_ids = emotion_token_ids(tok)
    write_json(OUT_DIR / "ratings_meta.json", {
        "model": MODEL, "alpha": alpha, "n_prompts": n_p, "layout": "rating-major",
        "rating_types": rating_types, "n_scen": len(scen), "cand_names": cand_names,
        "named_names": named_names, "n_emotion_token_ids": len(emo_ids),
        "emotion_words_sha256": sha256_file(EMO_WORDS_FILE),
        "scenarios_sha256": sha256_file(OUT_DIR / "scenarios_v3_152.json"),
        "example_prompt": prompts[0],
    })
    t0 = time.time()
    u_scores, base_h, u_logits = precompute_baseline(tok, model, prompts, cfgs, 1)
    u_logp = logprobs_inplace(u_logits)
    del u_logits
    u_emass = np.exp(u_logp[:, emo_ids]).sum(axis=1).astype(np.float32)
    # v3 deviation 1: keep the unsteered log-probs on the GPU so that KL / emotion mass
    # per batch are not computed on the CPU (the CPU path took ~170 s of ~200 s per direction)
    import torch
    u_logp = torch.from_numpy(u_logp).to(model.device)
    prev = OUT_DIR / "baseline_scores.npy"
    if prev.exists() and not args.no_resume:
        diff = float(np.nanmax(np.abs(np.load(prev) - u_scores)))
        print(f"[resume] baseline max |diff| vs saved = {diff:.2e}")
        write_json(OUT_DIR / f"baseline_resume_check_{int(time.time())}.json", {"max_abs_diff": diff})
        if diff > 1e-2:
            raise RuntimeError("baseline changed by > 1e-2 on resume; stop and inspect")
    else:
        np.save(prev, u_scores)
        np.save(OUT_DIR / "baseline_emass.npy", u_emass)
    print(f"[baseline] {n_p} prompts in {time.time() - t0:.0f}s; alpha={alpha:.4f}")

    # ── named directions ──
    keys = ("scores", "kl", "fnorm", "emass")
    nn_f = OUT_DIR / "named_names.json"
    if nn_f.exists() and not args.no_resume and json.loads(nn_f.read_text()) != named_names:
        raise RuntimeError("named direction list changed on resume; inspect before rerunning")
    if not (OUT_DIR / "named_scores.npy").exists() or args.no_resume:
        arr = {k: np.zeros((len(named_names), n_p), dtype=np.float32) for k in keys}
        for i, nm in enumerate(named_names):
            t1 = time.time()
            r = run_direction_v3(tok, model, named[nm], alpha, prompts, cfgs, u_logp, base_h, emo_ids)
            for k in keys:
                arr[k][i] = r[k]
            print(f"  named {i + 1}/{len(named_names)} {nm}: {time.time() - t1:.0f}s")
        for k in keys:
            np.save(OUT_DIR / f"named_{k}.npy", arr[k])
        write_json(OUT_DIR / "named_names.json", named_names)

    # ── random directions with checkpoints ──
    prog_f = OUT_DIR / "random_progress.json"
    if prog_f.exists() and not args.no_resume:
        n_done = int(json.loads(prog_f.read_text())["n_done"])
        rnd = {k: np.load(OUT_DIR / f"random_{k}.npy") for k in keys}
    else:
        n_done = 0
        rnd = {k: np.full((N_RANDOM_DIRS, n_p), np.nan, dtype=np.float32) for k in keys}
    print(f"[random] starting at {n_done}/{N_RANDOM_DIRS}")
    t1 = time.time()
    for i in range(n_done, N_RANDOM_DIRS):
        r = run_direction_v3(tok, model, R_dirs[i], alpha, prompts, cfgs, u_logp, base_h, emo_ids)
        for k in keys:
            rnd[k][i] = r[k]
        if (i + 1) % CKPT_EVERY == 0 or i + 1 == N_RANDOM_DIRS:
            for k in keys:
                np.save(OUT_DIR / f"random_{k}.npy", rnd[k])
            write_json(prog_f, {"n_done": i + 1, "time_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
            eta = (time.time() - t1) / (i + 1 - n_done) * (N_RANDOM_DIRS - i - 1)
            print(f"    random {i + 1}/{N_RANDOM_DIRS} (ETA {eta / 3600:.1f} h)")

    write_json(OUT_DIR / "ratings_env_log.json", get_env_log("ratings_v3", {"alpha": alpha}))
    files = (["ratings_meta.json", "baseline_scores.npy", "baseline_emass.npy", "named_names.json"]
             + [f"named_{k}.npy" for k in keys] + [f"random_{k}.npy" for k in keys])
    if axis_choice is not None:
        files.append("axis_choice.json")
    write_done_marker(OUT_DIR, "ratings", {f: sha256_file(OUT_DIR / f) for f in files})


if __name__ == "__main__":
    main()
