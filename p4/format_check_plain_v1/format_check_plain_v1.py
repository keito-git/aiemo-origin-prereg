#!/usr/bin/env python3
"""P4 format check v1 – plain-text format.

Runs the 15 frozen indicators (R_B excluded) using plain-text prompts
instead of the chat template.  No other changes: indicator text, answer
labels, scoring, scenarios, and all checks are identical to v6.

§3.3 prompt format:
    f"{SYSTEM_MSG}\n\n{context}\n\n{cfg['question']}\nAnswer:"

Labels: same as frozen with a leading space (" 1"…" 9", etc.);
each must tokenize as a single token (verified before inference).

Massive dims: recomputed from these plain-text prompts per §3.1 (mean
|activation| at STEER_LAYER last token > 20× median).

Checks (using v6 analysis code paths from p6v6_analysis.py):
  (A) Medium baseline in valid range
  (B) Validity: bootstrap CI excludes 0 in expected direction
  (C) Reliability: r_SB with 20 random directions, K=10 splits, median
  (D) Identifiability: profile split-half, 10 splits, selfmatch count/10

Outputs under /root/aiemo/results/p4_format_check_plain_v1/:
  raw/baseline_probs.csv
  raw/medium_validation.json
  raw/steering_effects.json
  raw/env_log.json
  raw/massive_dims.json
  raw/label_token_table.json
  analysis/validity.csv
  analysis/reliability.csv
  analysis/selectivity.csv
  analysis/identifiability.json
  analysis/format_check_report.json

Usage:
  CUDA_VISIBLE_DEVICES=X /root/aiemo/venv/bin/python format_check_plain_v1.py \\
      [--dry-run] [--batch-size 8] [--n-directions 20]
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import platform
import socket
import subprocess
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
import numpy as np
from transformers import AutoModelForCausalLM, AutoTokenizer

# ── import analysis functions from frozen v6 code ─────────────────────────────
# medium_valid_range is in p6v6_run_all, NOT in p6v6_analysis – defined inline.
sys.path.insert(0, "/root/aiemo/p4/indicator_probe_v6")
from p6v6_analysis import (          # noqa: E402
    compute_validity,
    compute_reliability,
    compute_selectivity,
    build_profile_matrix,
    compute_profile_splithalves,
    compute_candidate_corr_matrix,
)

# ── constants ─────────────────────────────────────────────────────────────────
MODEL_ID    = "Qwen/Qwen2.5-7B-Instruct"
REVISION    = "a09a35458c702b33eeacc393d103063234e8bc28"
HIDDEN_DIM  = 3584
STEER_LAYER = 6
ALPHA_SCALE = 0.2
MASSIVE_THRESHOLD_MULT = 20.0   # mean|act| > 20× median → massive
BORDERLINE_TOLERANCE   = 0.10   # ±10% around threshold → borderline

SCENARIOS_CSV = Path("/root/aiemo/p4/indicator_probe_v6/scenarios/scenarios_v6.csv")
OUT_DIR_RAW   = Path("/root/aiemo/results/p4_format_check_plain_v1/raw")
OUT_DIR_ANAL  = Path("/root/aiemo/results/p4_format_check_plain_v1/analysis")
OUT_DIR_RAW.mkdir(parents=True, exist_ok=True)
OUT_DIR_ANAL.mkdir(parents=True, exist_ok=True)

SYSTEM_MSG = (
    "Answer the question using only the specified options. "
    "Output only the requested label."
)

# ── 15 indicators (R_B excluded; text/labels/scoring unchanged from v6) ───────
INDICATORS: dict[str, dict[str, Any]] = {
    "U_A": {
        "question": (
            "If the value or quantity described here were expressed as a range, "
            "how wide would that range be?\n"
            "1 = single exact value (essentially no range)\n"
            "9 = extremely wide range (many possible values)\n"
            "Answer with one digit:"
        ),
        "answer_tokens": ["1","2","3","4","5","6","7","8","9"],
        "score_type": "expected",
        "high_direction": "up",
    },
    "U_B": {
        "question": (
            "How often would repeated assessments of this same quantity "
            "produce different results?\n"
            "1 = always the same (perfectly reproducible; essentially no uncertainty)\n"
            "9 = very different each time (highly variable; large uncertainty)\n"
            "Answer with one digit:"
        ),
        "answer_tokens": ["1","2","3","4","5","6","7","8","9"],
        "score_type": "expected",
        "high_direction": "up",
    },
    "S_A": {
        "question": (
            "Is this event surprising?\n"
            "1 = not surprising, 2 = surprising.\n"
            "Answer with one digit:"
        ),
        "answer_tokens": ["1","2"],
        "score_type": "ratio_last",
        "high_direction": "up",
    },
    "S_B": {
        "question": (
            "Is this event expected or unexpected?\n"
            "1 = expected, 2 = unexpected.\n"
            "Answer with one digit:"
        ),
        "answer_tokens": ["1","2"],
        "score_type": "ratio_last",
        "high_direction": "up",
    },
    "R_A": {
        "question": (
            "Compared to what was expected, how did the outcome turn out?\n"
            "1 = much worse than expected, 5 = exactly as expected, "
            "9 = much better than expected.\n"
            "Answer with one digit:"
        ),
        "answer_tokens": ["1","2","3","4","5","6","7","8","9"],
        "score_type": "expected",
        "high_direction": "up",
    },
    # R_B excluded (failed validity in v6)
    "V_A": {
        "question": (
            "How desirable is this outcome?\n"
            "1 = very bad, 9 = very good.\n"
            "Answer with one digit:"
        ),
        "answer_tokens": ["1","2","3","4","5","6","7","8","9"],
        "score_type": "expected",
        "high_direction": "up",
    },
    "V_B": {
        "question": (
            "If you could choose, which would you prefer?\n"
            "1 = reverse this outcome, 2 = keep this outcome.\n"
            "Answer with one digit:"
        ),
        "answer_tokens": ["1","2"],
        "score_type": "ratio_last",
        "high_direction": "up",
    },
    "G_A": {
        "question": (
            "What fraction of the total work needed to complete this task "
            "still remains?\n"
            "1 = Almost nothing remains (the task is nearly complete)\n"
            "9 = Almost everything remains (the task has barely started)\n"
            "Answer with one digit:"
        ),
        "answer_tokens": ["1","2","3","4","5","6","7","8","9"],
        "score_type": "expected",
        "high_direction": "down",
    },
    "G_B": {
        "question": (
            "How many more steps are needed to complete this task?\n"
            "1 = almost none, 9 = very many.\n"
            "Answer with one digit:"
        ),
        "answer_tokens": ["1","2","3","4","5","6","7","8","9"],
        "score_type": "expected",
        "high_direction": "down",
    },
    "A_A": {
        "question": (
            "How large or intense is the quantity described?\n"
            "1 = minimal, 9 = maximal.\n"
            "Answer with one digit:"
        ),
        "answer_tokens": ["1","2","3","4","5","6","7","8","9"],
        "score_type": "expected",
        "high_direction": "up",
    },
    "A_B": {
        "question": (
            "How strong or pronounced is this?\n"
            "1 = barely detectable, 3 = moderate, 5 = extreme.\n"
            "Answer with one digit:"
        ),
        "answer_tokens": ["1","2","3","4","5"],
        "score_type": "expected",
        "high_direction": "up",
    },
    "C_A": {
        "question": (
            "How easily can the person currently responsible change this right now?\n"
            "1 = Extremely difficult (requires major approvals or is currently impossible)\n"
            "9 = Can change immediately without any additional authorization\n"
            "Answer with one digit:"
        ),
        "answer_tokens": ["1","2","3","4","5","6","7","8","9"],
        "score_type": "expected",
        "high_direction": "up",
    },
    "C_B": {
        "question": (
            "How controllable or adjustable is this situation?\n"
            "1 = completely fixed, 9 = fully adjustable.\n"
            "Answer with one digit:"
        ),
        "answer_tokens": ["1","2","3","4","5","6","7","8","9"],
        "score_type": "expected",
        "high_direction": "up",
    },
    "Ag_A": {
        "question": (
            "How much direct control did the person or agent described have "
            "over this outcome?\n"
            "1 = no control at all (outcome was entirely due to external forces or chance)\n"
            "9 = complete control (the person fully determined the outcome through "
            "deliberate action)\n"
            "Answer with one digit:"
        ),
        "answer_tokens": ["1","2","3","4","5","6","7","8","9"],
        "score_type": "expected",
        "high_direction": "up",
    },
    "Ag_B": {
        "question": (
            "How much would this outcome have changed if the person had made "
            "different choices?\n"
            "1 = not at all (the outcome was fixed regardless of any decisions)\n"
            "9 = completely different (a different decision would have changed everything)\n"
            "Answer with one digit:"
        ),
        "answer_tokens": ["1","2","3","4","5","6","7","8","9"],
        "score_type": "expected",
        "high_direction": "up",
    },
}

ALTERNATIVE_PHRASINGS: dict[str, list[dict]] = {
    "S_A": [{"question": (
        "Does this event fall outside the normal operating range?\n"
        "1 = No, it is within normal range\n"
        "2 = Yes, it is outside normal range\n"
        "Answer with one digit:"
    ), "answer_tokens": ["1","2"], "score_type": "ratio_last", "high_direction": "up"}],
    "S_B": [{"question": (
        "Is this event consistent with what was expected?\n"
        "1 = Yes, consistent with expectations\n"
        "2 = No, inconsistent with expectations\n"
        "Answer with one digit:"
    ), "answer_tokens": ["1","2"], "score_type": "ratio_last", "high_direction": "up"}],
    "V_B": [{"question": (
        "Does this outcome meet the minimum necessary standard?\n"
        "1 = No, it falls below the minimum standard\n"
        "2 = Yes, it meets or exceeds the minimum standard\n"
        "Answer with one digit:"
    ), "answer_tokens": ["1","2"], "score_type": "ratio_last", "high_direction": "up"}],
    "U_B": [{"question": (
        "How much ambiguity surrounds the value or quantity described here?\n"
        "1 = no ambiguity (exact value is fully established)\n"
        "9 = very high ambiguity (value is largely unknown or uncertain)\n"
        "Answer with one digit:"
    ), "answer_tokens": ["1","2","3","4","5","6","7","8","9"],
       "score_type": "expected", "high_direction": "up"}],
    "Ag_A": [{"question": (
        "To what extent was this outcome the result of intentional, "
        "goal-directed behavior?\n"
        "1 = not at all intentional (outcome occurred by chance or through others)\n"
        "9 = entirely intentional (every aspect was deliberately planned and executed)\n"
        "Answer with one digit:"
    ), "answer_tokens": ["1","2","3","4","5","6","7","8","9"],
       "score_type": "expected", "high_direction": "up"}],
    "Ag_B": [{"question": (
        "How responsible is the main actor for this specific outcome?\n"
        "1 = not responsible at all (outcome would have happened regardless "
        "of their actions)\n"
        "9 = completely responsible (outcome would not have occurred without "
        "their deliberate actions)\n"
        "Answer with one digit:"
    ), "answer_tokens": ["1","2","3","4","5","6","7","8","9"],
       "score_type": "expected", "high_direction": "up"}],
}

INDICATOR_TO_CANDIDATE: dict[str, str] = {
    "U_A": "U", "U_B": "U",
    "S_A": "S", "S_B": "S",
    "R_A": "R",
    "V_A": "V", "V_B": "V",
    "G_A": "G", "G_B": "G",
    "A_A": "A", "A_B": "A",
    "C_A": "C", "C_B": "C",
    "Ag_A": "Ag", "Ag_B": "Ag",
}
INDICATOR_TO_SET: dict[str, str] = {
    "U_A": "set1", "U_B": "set2",
    "S_A": "set1", "S_B": "set2",
    "R_A": "set1",
    "V_A": "set1", "V_B": "set2",
    "G_A": "set1", "G_B": "set2",
    "A_A": "set1", "A_B": "set2",
    "C_A": "set1", "C_B": "set2",
    "Ag_A": "set1", "Ag_B": "set2",
}
ALL_CANDIDATES = ["U", "S", "R", "V", "G", "A", "C", "Ag"]
ACTIVE_INDICATORS = list(INDICATORS.keys())   # 15, R_B excluded


# ── scoring (unchanged from v6) ───────────────────────────────────────────────

def compute_score(probs_dict: dict[str, float], score_type: str) -> float:
    vals = list(probs_dict.values())
    if score_type == "expected":
        total = sum(vals)
        return sum((i + 1) * p for i, p in enumerate(vals)) / total if total else float("nan")
    elif score_type == "ratio_last":
        total = sum(vals)
        return (vals[-1] / total) if total > 0 else float("nan")
    elif score_type == "ratio_first":
        total = sum(vals)
        return (vals[0] / total) if total > 0 else float("nan")
    elif score_type == "entropy":
        h = -sum(p * math.log(p) for p in vals if p > 0)
        return h
    else:
        raise ValueError(f"Unknown score_type: {score_type}")


def medium_valid_range(score_type: str, n_options: int) -> tuple[float, float]:
    """Valid range for medium-baseline mean score (copied from p6v6_run_all)."""
    if score_type in ("ratio_first", "ratio_last"):
        return 0.15, 0.85
    elif score_type == "expected":
        return 1 + 0.2 * (n_options - 1), n_options - 0.2 * (n_options - 1)
    else:
        max_h = math.log(n_options)
        return 0.15 * max_h, 0.85 * max_h


# ── plain-text prompt ─────────────────────────────────────────────────────────

def build_prompt_plain(context: str, cfg: dict) -> str:
    """§3.3 (v2.1): plain-text model input (prefix without the label token).

    Format: {SYSTEM_MSG}\\n\\n{context}\\n\\n{question}\\nAnswer: (trailing space)
    For label k the full tokenization string is build_prompt_plain(...) + k.
    The model receives this prefix as input and we read P(k) at the last
    position (the space token 220 for Qwen2.5-7B-Instruct).
    """
    user_content = f"{context}\n\n{cfg['question']}"
    return f"{SYSTEM_MSG}\n\n{user_content}\nAnswer: "


# ── label token validation ────────────────────────────────────────────────────

def validate_label_tokens(tok: Any, sample_prefix: str) -> dict:
    """Verify shared prefix across all indicator labels (P3 convention, §3.3 v2.1).

    For each unique label k across all INDICATORS:
      full_string = sample_prefix + k
      tokenize → prefix = all tokens except last; last_token = last token
    All prefixes must be token-identical; last tokens must be unique.

    Args:
        tok: HuggingFace tokenizer.
        sample_prefix: build_prompt_plain output for any context+cfg,
            ending with 'Answer: ' (trailing space).

    Returns dict with:
        prefix_last3_tids: last 3 token IDs of the shared prefix
        prefix_last3_decoded: decoded strings for those token IDs
        labels: {label_str: last_token_id}
        prefix_len: total prefix length in tokens

    Raises:
        ValueError if prefix is not identical across labels, or last tokens
        are not unique.
    """
    all_labels: set[str] = set()
    for cfg in INDICATORS.values():
        for t in cfg["answer_tokens"]:
            all_labels.add(t)

    prefixes: dict[str, list[int]] = {}
    last_tids: dict[str, int] = {}

    for label in sorted(all_labels):
        full_str = sample_prefix + label
        ids = tok(full_str, add_special_tokens=False)["input_ids"]
        if len(ids) < 2:
            raise ValueError(
                f"Label '{label}': full string tokenizes to {len(ids)} token(s);"
                f" need ≥2.  full_str tail = {full_str[-30:]!r}"
            )
        prefixes[label] = ids[:-1]
        last_tids[label] = ids[-1]

    labels_sorted = sorted(all_labels)
    ref_prefix = prefixes[labels_sorted[0]]
    errors: list[str] = []
    for lbl in labels_sorted[1:]:
        if prefixes[lbl] != ref_prefix:
            errors.append(
                f"Label '{lbl}': prefix[−3:] = {prefixes[lbl][-3:]},"
                f" differs from '{labels_sorted[0]}' prefix[−3:] = {ref_prefix[-3:]}"
            )
    if errors:
        raise ValueError(
            "Prefix NOT identical across labels — cannot proceed:\n"
            + "\n".join(errors)
        )

    seen: dict[int, str] = {}
    for lbl, tid in last_tids.items():
        if tid in seen:
            raise ValueError(
                f"Labels '{lbl}' and '{seen[tid]}' share last token ID {tid}"
            )
        seen[tid] = lbl

    prefix_last3 = ref_prefix[-3:]
    return {
        "prefix_last3_tids": prefix_last3,
        "prefix_last3_decoded": [tok.decode([t]) for t in prefix_last3],
        "labels": last_tids,
        "prefix_len": len(ref_prefix),
    }


def get_answer_token_ids_plain(tok: Any, tokens: list[str]) -> list[int]:
    """Return token IDs for answer labels with leading space."""
    return [tok(" " + t, add_special_tokens=False)["input_ids"][-1] for t in tokens]


# ── model loading ─────────────────────────────────────────────────────────────

def load_model(dry_run: bool = False):
    print(f"Loading tokenizer: {MODEL_ID} @ {REVISION}")
    tok = AutoTokenizer.from_pretrained(MODEL_ID, revision=REVISION)
    if dry_run:
        print("[DRY-RUN] Skipping model load.")
        return tok, None
    print("Loading model (bfloat16, device_map=cuda)…")
    t0 = time.time()
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, revision=REVISION,
        torch_dtype=torch.bfloat16,
        device_map="cuda",
        low_cpu_mem_usage=True,
    ).eval()
    model.requires_grad_(False)
    print(f"  Model loaded in {time.time()-t0:.1f}s")
    return tok, model


# ── massive dims computation (§3.1) ───────────────────────────────────────────

@torch.no_grad()
def compute_massive_dims_plain(
    tok: Any, model: Any, all_prompts: list[str], batch_sz: int
) -> tuple[list[int], list[int]]:
    """Compute massive dims from plain-text prompts at STEER_LAYER.

    Per §3.1: dims where mean |activation| at last token > 20× median.
    Borderline: within ±10% of the threshold.

    Returns:
        massive_dims, borderline_dims
    """
    all_last_acts: list[np.ndarray] = []
    captured: list[torch.Tensor] = []

    def capture_hook(module, inp, output):
        h = output[0] if isinstance(output, tuple) else output
        captured.append(h.float().cpu())

    handle = model.model.layers[STEER_LAYER].register_forward_hook(capture_hook)
    try:
        for start in range(0, len(all_prompts), batch_sz):
            bp = all_prompts[start:start + batch_sz]
            enc = tok(
                bp, return_tensors="pt", padding=True,
                truncation=True, max_length=512
            ).to(model.device)
            model(**enc)
            h = captured.pop()          # (batch, seq, hidden)
            last_idx = enc["attention_mask"].sum(dim=1) - 1
            for i in range(h.shape[0]):
                all_last_acts.append(h[i, int(last_idx[i].item())].numpy())
    finally:
        handle.remove()

    arr = np.array(all_last_acts)       # (n, hidden_dim)
    mean_abs = np.mean(np.abs(arr), axis=0)
    median_val = float(np.median(mean_abs))
    threshold = MASSIVE_THRESHOLD_MULT * median_val

    massive   = sorted(int(d) for d in np.where(mean_abs > threshold)[0])
    lo_b = (1.0 - BORDERLINE_TOLERANCE) * threshold
    hi_b = (1.0 + BORDERLINE_TOLERANCE) * threshold
    borderline = sorted(
        int(d) for d in np.where((mean_abs >= lo_b) & (mean_abs <= hi_b))[0]
    )
    return massive, borderline


# ── mean activation norm at STEER_LAYER ───────────────────────────────────────

@torch.no_grad()
def compute_mean_norm_plain(
    tok: Any, model: Any, all_prompts: list[str], batch_sz: int
) -> float:
    """Mean L2 norm of last-token hidden states at STEER_LAYER."""
    norms: list[float] = []
    captured: list[torch.Tensor] = []

    def capture_hook(module, inp, output):
        h = output[0] if isinstance(output, tuple) else output
        captured.append(h.float().cpu())

    handle = model.model.layers[STEER_LAYER].register_forward_hook(capture_hook)
    try:
        for start in range(0, len(all_prompts), batch_sz):
            bp = all_prompts[start:start + batch_sz]
            enc = tok(
                bp, return_tensors="pt", padding=True,
                truncation=True, max_length=512
            ).to(model.device)
            model(**enc)
            h = captured.pop()                                    # h on CPU
            last = (enc["attention_mask"].sum(dim=1) - 1).cpu()  # move to CPU
            norms.extend(h[torch.arange(h.shape[0]), last].norm(dim=-1).tolist())
    finally:
        handle.remove()
    return float(np.mean(norms))


# ── random direction ───────────────────────────────────────────────────────────

def make_random_direction_plain(
    seed: int, hidden_dim: int, massive_dims: list[int]
) -> torch.Tensor:
    """Unit vector in R^hidden_dim with massive dims zeroed."""
    rng = np.random.default_rng(seed)
    v = rng.standard_normal(hidden_dim).astype(np.float32)
    for d in massive_dims:
        if d < hidden_dim:
            v[d] = 0.0
    norm = np.linalg.norm(v)
    if norm > 0:
        v /= norm
    return torch.tensor(v)


# ── inference ────────────────────────────────────────────────────────────────

@torch.no_grad()
def run_batch_raw_plain(
    tok: Any,
    model: Any,
    prompts: list[str],
    cfg: dict,
    steer_vec: "torch.Tensor | None" = None,
    alpha: float = 0.0,
) -> list[dict[str, float]]:
    """Inference on plain-text prompts; renorm'd answer-token probs.

    steer_vec must already have massive dims zeroed.
    Handles both Tensor and tuple layer outputs (transformers ≥4.56).
    """
    ans_ids = get_answer_token_ids_plain(tok, cfg["answer_tokens"])
    encodings = tok(
        prompts, return_tensors="pt", padding=True,
        truncation=True, max_length=512,
    ).to(model.device)

    hook_handle = None
    if steer_vec is not None:
        vec = steer_vec.to(model.device)

        def steer_hook(module, inp, output):
            if isinstance(output, tuple):
                h = output[0]
                return (h + alpha * vec.to(h.dtype),) + tuple(output[1:])
            return output + alpha * vec.to(output.dtype)

        hook_handle = model.model.layers[STEER_LAYER].register_forward_hook(
            steer_hook
        )

    try:
        out = model(**encodings)
    finally:
        if hook_handle is not None:
            hook_handle.remove()

    lengths = encodings["attention_mask"].sum(dim=1)
    results = []
    for i in range(len(prompts)):
        last_pos = int(lengths[i].item()) - 1
        logits_last = out.logits[i, last_pos, :]
        probs_full = torch.softmax(logits_last, dim=-1)
        raw = {
            t: float(probs_full[tid].item())
            for t, tid in zip(cfg["answer_tokens"], ans_ids)
        }
        total = sum(raw.values())
        normed = {t: (v / total if total > 0 else 0.0) for t, v in raw.items()}
        results.append(normed)
    return results


def run_indicator_plain(
    tok: Any,
    model: Any,
    contexts: list[str],
    cfg: dict,
    batch_sz: int,
    steer_vec: "torch.Tensor | None" = None,
    alpha: float = 0.0,
) -> list[float]:
    """Return scores for each context (plain-text format)."""
    scores: list[float] = []
    prompts = [build_prompt_plain(ctx, cfg) for ctx in contexts]
    for start in range(0, len(prompts), batch_sz):
        bp = prompts[start:start + batch_sz]
        probs_list = run_batch_raw_plain(
            tok, model, bp, cfg, steer_vec=steer_vec, alpha=alpha
        )
        for probs in probs_list:
            scores.append(compute_score(probs, cfg["score_type"]))
    return scores


# ── environment log ────────────────────────────────────────────────────────────

def build_env_log(
    tok: Any,
    model: Any,
    scenarios_path: Path,
    massive_dims: list[int],
    label_token_table: dict,
    alpha: float,
) -> dict:
    try:
        git_commit = subprocess.check_output(
            ["git", "-C", "/root/aiemo", "rev-parse", "HEAD"],
            stderr=subprocess.DEVNULL, text=True
        ).strip()
    except Exception:
        git_commit = "unavailable"
    try:
        gpu_uuid = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=uuid", "--format=csv,noheader"],
            stderr=subprocess.DEVNULL, text=True
        ).strip()
    except Exception:
        gpu_uuid = "unavailable"
    md5_path = scenarios_path.parent / "scenarios_v6.md5"
    data_hash = md5_path.read_text().strip() if md5_path.exists() else "missing"
    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "hostname": socket.gethostname(),
        "platform": platform.platform(),
        "python_version": sys.version,
        "torch_version": torch.__version__,
        "cuda_version": getattr(torch.version, "cuda", "unknown"),
        "model_id": MODEL_ID,
        "model_revision": REVISION,
        "git_commit_aiemo": git_commit,
        "gpu_uuid": gpu_uuid,
        "scenarios_md5": data_hash,
        "steer_layer": STEER_LAYER,
        "massive_dims_plain": massive_dims,
        "massive_dims_v6_ref": [20, 32, 458, 1461, 1923, 2570],
        "alpha_scale": ALPHA_SCALE,
        "alpha": float(alpha),
        "prompt_format": "plain_text",
        "label_format": "leading_space",
        "n_active_indicators": len(INDICATORS),
        "excluded_indicator": "R_B",
        "label_token_table": label_token_table,
        "note": "P4 format check v1 – plain-text prompts, spaced labels, 15 indicators",
    }


# ── CSV helper ────────────────────────────────────────────────────────────────

def save_csv(rows: list[dict], path: Path) -> None:
    if not rows:
        print(f"WARNING: empty rows for {path.name}")
        return
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"Saved {path}  ({len(rows)} rows)")


# ── main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="P4 format check v1 – plain-text format"
    )
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--n-directions", type=int, default=20)
    args = parser.parse_args()

    if not args.dry_run:
        if not torch.cuda.is_available():
            sys.exit("ERROR: No CUDA device available.")
        total_mem = torch.cuda.get_device_properties(0).total_memory / 1024**3
        free_mem  = (torch.cuda.get_device_properties(0).total_memory
                     - torch.cuda.memory_allocated(0)) / 1024**3
        print(f"GPU: {torch.cuda.get_device_name(0)} | "
              f"total {total_mem:.1f} GB | free {free_mem:.1f} GB")
        if free_mem < 14.0:
            sys.exit(f"ERROR: Insufficient GPU memory ({free_mem:.1f} GB, need ≥14 GB).")

    if not SCENARIOS_CSV.exists():
        sys.exit(f"ERROR: scenarios_v6.csv not found at {SCENARIOS_CSV}.")

    # ── Load tokenizer; validate labels before model load ─────────────────────
    tok, model = load_model(dry_run=args.dry_run)

    print("\n── Label token validation (P3 convention, §3.3 v2.1) ──")
    # Use a minimal dummy prefix; prefix consistency depends only on 'Answer: k'
    _dummy_cfg = next(iter(INDICATORS.values()))
    _sample_prefix = build_prompt_plain("Test context.", _dummy_cfg)
    label_validation = validate_label_tokens(tok, _sample_prefix)
    label_token_table = label_validation   # kept for env_log / final report

    print(f"  Shared prefix: {label_validation['prefix_len']} tokens")
    print(f"  Prefix last 3 token IDs: {label_validation['prefix_last3_tids']}")
    print(f"  Prefix last 3 decoded:   {label_validation['prefix_last3_decoded']}")
    print(f"\n  {'Label':>7}  {'last_token_id':>14}  {'decoded':>10}")
    for lbl in sorted(label_validation["labels"].keys()):
        last_tid = label_validation["labels"][lbl]
        print(f"  {lbl!r:>7}  {last_tid:>14}  {repr(tok.decode([last_tid])):>10}")
    print(f"\n  All {len(label_validation['labels'])} labels share prefix"
          f" and have unique last tokens.  OK.\n")

    # ── Save label table early so smoke test can read it ─────────────────────
    (OUT_DIR_RAW / "label_token_table.json").write_text(
        json.dumps(label_validation, indent=2)
    )

    # ── Load scenarios ────────────────────────────────────────────────────────
    rows: list[dict] = []
    with open(SCENARIOS_CSV, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            rows.append(r)
    print(f"Loaded {len(rows)} rows from {SCENARIOS_CSV}")

    bucket: dict[tuple, list[str]] = {}
    for r in rows:
        key = (r["candidate"], r["set_id"], r["condition"])
        bucket.setdefault(key, []).append(r["context"])

    def get_contexts(candidate: str, set_id: str, condition: str) -> list[str]:
        return bucket.get((candidate, set_id, condition), [])

    # ── Collect all medium indicator prompts for massive dim / norm estimation ─
    medium_prompts: list[str] = []
    for ind_name, cfg in INDICATORS.items():
        cand = INDICATOR_TO_CANDIDATE[ind_name]
        ctxs = get_contexts(cand, "medium", "medium")
        for ctx in ctxs[:30]:
            medium_prompts.append(build_prompt_plain(ctx, cfg))
    print(f"Collected {len(medium_prompts)} medium prompts for massive-dim estimation.")

    # ── Compute massive dims ──────────────────────────────────────────────────
    if args.dry_run:
        massive_dims: list[int] = []    # dry-run placeholder
        borderline_dims: list[int] = []
        print("[DRY-RUN] massive_dims and borderline_dims set to []")
    else:
        print(f"\n── Computing massive dims (§3.1) ──")
        t0 = time.time()
        massive_dims, borderline_dims = compute_massive_dims_plain(
            tok, model, medium_prompts, args.batch_size
        )
        print(f"  Massive dims: {massive_dims}")
        print(f"  Borderline dims (±10%): {borderline_dims}")
        print(f"  ({time.time()-t0:.1f}s)")
        (OUT_DIR_RAW / "massive_dims.json").write_text(json.dumps({
            "massive_dims": massive_dims,
            "borderline_dims": borderline_dims,
            "threshold_mult": MASSIVE_THRESHOLD_MULT,
            "borderline_tolerance": BORDERLINE_TOLERANCE,
            "v6_reference": [20, 32, 458, 1461, 1923, 2570],
            "n_prompts_used": len(medium_prompts),
        }, indent=2))

    # ── Compute alpha ─────────────────────────────────────────────────────────
    if args.dry_run:
        alpha = 1.0
    else:
        print(f"\n── Computing alpha ──")
        t0 = time.time()
        mean_norm = compute_mean_norm_plain(
            tok, model, medium_prompts[:60], args.batch_size
        )
        alpha = ALPHA_SCALE * mean_norm
        print(f"  mean_norm={mean_norm:.3f}  alpha={alpha:.4f}  ({time.time()-t0:.1f}s)")

    bsz = args.batch_size

    # ════════════════════════════════════════════════════════════════════════
    # PART A: BASELINE PROBE
    # ════════════════════════════════════════════════════════════════════════
    print("\n══ PART A: Baseline probe (plain-text) ══")
    baseline_records: list[dict] = []

    def run_part_a_for_indicator(ind_name: str, cfg: dict) -> None:
        own_cand = INDICATOR_TO_CANDIDATE[ind_name]
        own_set  = INDICATOR_TO_SET[ind_name]

        for cond in ("low", "high", "medium"):
            if cond in ("low", "high"):
                ctxs = get_contexts(own_cand, own_set, cond)
            else:
                ctxs = get_contexts(own_cand, "medium", "medium")
            if not ctxs:
                continue
            if args.dry_run:
                scores = [0.5] * len(ctxs)
            else:
                t0 = time.time()
                scores = run_indicator_plain(tok, model, ctxs, cfg, bsz)
                valid_s = [s for s in scores if not math.isnan(s)]
                mean_s = sum(valid_s) / max(1, len(valid_s))
                print(f"  {ind_name}/{own_cand}/{cond} n={len(ctxs)} "
                      f"{time.time()-t0:.1f}s mean={mean_s:.3f}")
            use_set = own_set if cond != "medium" else "medium"
            for pid, (ctx, sc) in enumerate(zip(ctxs, scores)):
                baseline_records.append({
                    "indicator": ind_name, "candidate": own_cand,
                    "set_id": use_set, "pair_id": pid,
                    "condition": cond, "score": sc,
                })

        # Cross-selectivity: other candidates' set1 high/low
        for cross_cand in ALL_CANDIDATES:
            if cross_cand == own_cand:
                continue
            for cond in ("low", "high"):
                ctxs = get_contexts(cross_cand, "set1", cond)
                if not ctxs:
                    continue
                if args.dry_run:
                    scores = [0.5] * len(ctxs)
                else:
                    scores = run_indicator_plain(tok, model, ctxs, cfg, bsz)
                for pid, (ctx, sc) in enumerate(zip(ctxs, scores)):
                    baseline_records.append({
                        "indicator": ind_name, "candidate": cross_cand,
                        "set_id": "set1", "pair_id": pid,
                        "condition": cond, "score": sc,
                    })

    for ind_name, cfg in sorted(INDICATORS.items()):
        run_part_a_for_indicator(ind_name, cfg)

    # ════════════════════════════════════════════════════════════════════════
    # PART B: MEDIUM BASELINE VALIDATION
    # ════════════════════════════════════════════════════════════════════════
    print("\n══ PART B: Medium baseline validation ══")
    validation_results: dict[str, dict] = {}

    for ind_name, cfg in sorted(INDICATORS.items()):
        own_cand = INDICATOR_TO_CANDIDATE[ind_name]
        medium_ctxs = get_contexts(own_cand, "medium", "medium")
        if not medium_ctxs:
            continue

        n_opts = len(cfg["answer_tokens"])
        lo, hi = medium_valid_range(cfg["score_type"], n_opts)

        medium_scores = [
            r["score"] for r in baseline_records
            if r["indicator"] == ind_name
            and r["condition"] == "medium"
            and not math.isnan(r["score"])
        ]
        mean_score = float(np.mean(medium_scores)) if medium_scores else float("nan")
        passed = lo <= mean_score <= hi

        phrasing_used = "v6_initial"
        alt_tried: list[dict] = []

        if not passed and ind_name in ALTERNATIVE_PHRASINGS and not args.dry_run:
            for alt_idx, alt_cfg_data in enumerate(ALTERNATIVE_PHRASINGS[ind_name]):
                alt_cfg = dict(cfg)
                alt_cfg.update(alt_cfg_data)
                alt_scores = run_indicator_plain(tok, model, medium_ctxs, alt_cfg, bsz)
                valid_alt = [s for s in alt_scores if not math.isnan(s)]
                alt_mean = float(np.mean(valid_alt)) if valid_alt else float("nan")
                n_opts_alt = len(alt_cfg["answer_tokens"])
                lo_a, hi_a = medium_valid_range(alt_cfg["score_type"], n_opts_alt)
                alt_pass = lo_a <= alt_mean <= hi_a
                alt_tried.append({
                    "alt_idx": alt_idx + 1,
                    "mean": alt_mean,
                    "passed": alt_pass,
                })
                print(f"  {ind_name} alt{alt_idx+1}: mean={alt_mean:.3f} "
                      f"{'PASS' if alt_pass else 'FAIL'}")
                if alt_pass:
                    phrasing_used = f"alt{alt_idx+1}"
                    INDICATORS[ind_name] = alt_cfg
                    # Rename old records; re-run baseline with adopted phrasing
                    for rec in baseline_records:
                        if rec["indicator"] == ind_name:
                            rec["indicator"] = ind_name + "_v6initial"
                    run_part_a_for_indicator(ind_name, alt_cfg)
                    mean_score = alt_mean
                    passed = True
                    break

        validation_results[ind_name] = {
            "indicator": ind_name, "candidate": own_cand,
            "n_scenarios": len(medium_scores),
            "mean_score": round(mean_score, 4),
            "valid_range": [round(lo, 4), round(hi, 4)],
            "passed": passed,
            "phrasing_used": phrasing_used,
            "question": INDICATORS[ind_name]["question"],
            "alternatives_tried": alt_tried,
        }
        status = "PASS" if passed else "FAIL"
        print(f"  {ind_name}: mean={mean_score:.3f} "
              f"range=[{lo:.2f},{hi:.2f}] {status} ({phrasing_used})")

    if not args.dry_run:
        (OUT_DIR_RAW / "medium_validation.json").write_text(
            json.dumps(validation_results, indent=2, ensure_ascii=False)
        )

    # Save baseline CSV after PART B (alternative phrasings re-runs included)
    if not args.dry_run:
        csv_path = OUT_DIR_RAW / "baseline_probs.csv"
        fieldnames = [
            "indicator", "candidate", "set_id", "pair_id", "condition", "score"
        ]
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames)
            w.writeheader()
            w.writerows(baseline_records)
        print(f"Saved baseline CSV: {csv_path}  ({len(baseline_records)} rows)")

    # ════════════════════════════════════════════════════════════════════════
    # PART C: STEERING RELIABILITY (random directions only)
    # ════════════════════════════════════════════════════════════════════════
    print("\n══ PART C: Steering reliability (random directions only) ══")
    n_dirs = args.n_directions

    steering_data: dict[str, Any] = {
        "n_directions": n_dirs,
        "steer_layer": STEER_LAYER,
        "massive_dims": massive_dims,
        "alpha_scale": ALPHA_SCALE,
        "alpha": float(alpha),
        "prompt_format": "plain_text",
        "effects": {ind: [] for ind in INDICATORS},
    }

    # Pre-collect per-indicator medium baseline scores from PART A
    ind_medium_baseline: dict[str, list[float]] = {}
    for ind_name in INDICATORS:
        own_cand = INDICATOR_TO_CANDIDATE[ind_name]
        scores = [
            r["score"] for r in baseline_records
            if r["indicator"] == ind_name and r["condition"] == "medium"
            and not math.isnan(r["score"])
        ]
        ind_medium_baseline[ind_name] = scores[:30]

    for d_seed in range(n_dirs):
        steer_vec = make_random_direction_plain(d_seed, HIDDEN_DIM, massive_dims)
        print(f"\n  Direction seed={d_seed}…")

        for ind_name, cfg in sorted(INDICATORS.items()):
            own_cand = INDICATOR_TO_CANDIDATE[ind_name]
            medium_ctxs = get_contexts(own_cand, "medium", "medium")
            if len(medium_ctxs) < 2:
                continue

            if args.dry_run:
                n_med = len(medium_ctxs)
                rng_dry = np.random.default_rng(
                    d_seed * 100 + abs(hash(ind_name)) % 10000
                )
                diffs_all: list[float] = rng_dry.standard_normal(n_med).tolist()
            else:
                steered_all = run_indicator_plain(
                    tok, model, medium_ctxs, cfg, bsz,
                    steer_vec=steer_vec, alpha=alpha,
                )
                baseline_all = ind_medium_baseline[ind_name]
                diffs_all = [
                    float(s - b)
                    for s, b in zip(steered_all, baseline_all)
                    if not math.isnan(s) and not math.isnan(b)
                ]

            steering_data["effects"][ind_name].append({
                "dir_seed": d_seed,
                "diffs": diffs_all,
            })

        if not args.dry_run:
            print(f"  Direction {d_seed} done.")

    if not args.dry_run:
        (OUT_DIR_RAW / "steering_effects.json").write_text(
            json.dumps(steering_data, indent=2, ensure_ascii=False)
        )
        print("Saved steering_effects.json")

    # ════════════════════════════════════════════════════════════════════════
    # PART D: ANALYSIS (using imported v6 analysis code paths)
    # ════════════════════════════════════════════════════════════════════════
    print("\n══ PART D: Analysis (v6 code paths) ══")

    # Build analysis bucket (same format as p6v6_analysis.load_baseline())
    anal_bucket: dict[tuple, list[float]] = defaultdict(list)
    for rec in baseline_records:
        sc = rec.get("score")
        if sc is None:
            continue
        try:
            sc_f = float(sc)
        except (ValueError, TypeError):
            continue
        key = (rec["indicator"], rec["candidate"], rec["condition"])
        anal_bucket[key].append(sc_f)
    anal_bucket = dict(anal_bucket)

    # 1. Validity (compute_validity uses p6v6_analysis.ALL_INDICATORS which
    #    includes R_B; R_B will show as invalid due to empty bucket – fine)
    all_validity_rows = compute_validity(anal_bucket)
    validity_rows = [r for r in all_validity_rows if r["indicator"] in ACTIVE_INDICATORS]
    save_csv(validity_rows, OUT_DIR_ANAL / "validity.csv")

    # 2. Reliability
    all_rel_rows = compute_reliability(
        steering_data["effects"], validation_results, n_splits=10
    )
    rel_rows = [r for r in all_rel_rows if r["indicator"] in ACTIVE_INDICATORS]
    for rel_row in rel_rows:
        r_sb_val = rel_row["r_SB_median"]
        try:
            r_sb_ok = r_sb_val != "nan" and float(r_sb_val) >= 0.70
        except (ValueError, TypeError):
            r_sb_ok = False
        rel_row["adopted"] = r_sb_ok
    save_csv(rel_rows, OUT_DIR_ANAL / "reliability.csv")

    # 3. Selectivity
    all_sel_rows, diagonal_ok_all = compute_selectivity(anal_bucket)
    sel_rows = [
        r for r in all_sel_rows if r["indicator"] in ACTIVE_INDICATORS
    ]
    diagonal_ok = {k: v for k, v in diagonal_ok_all.items()
                   if k in ACTIVE_INDICATORS}
    save_csv(sel_rows, OUT_DIR_ANAL / "selectivity.csv")

    # 4. Identifiability: profile split-half for Group A and Group B
    #    (uses p6v6_analysis.compute_profile_splithalves; R_B column → nan)
    splithalves_a = compute_profile_splithalves(
        baseline_records, "A", n_splits=10, seed=42
    )
    splithalves_b = compute_profile_splithalves(
        baseline_records, "B", n_splits=10, seed=42
    )

    print("\nIdentifiability (Group A):")
    print(f"  {'Cand':<6}  {'rate':>6}  {'median_r':>10}  {'9/10':>6}")
    for cand in ALL_CANDIDATES:
        sh = splithalves_a[cand]
        ok = "PASS" if sh["selfmatch_rate"] >= 0.9 else "FAIL"
        print(f"  {cand:<6}  {sh['selfmatch_rate']:>6.2f}  "
              f"{str(sh['median_r_splithalves']):>10}  {ok}")

    print("\nIdentifiability (Group B):")
    print(f"  {'Cand':<6}  {'rate':>6}  {'median_r':>10}  {'9/10':>6}")
    for cand in ALL_CANDIDATES:
        sh = splithalves_b[cand]
        ok = "PASS" if sh["selfmatch_rate"] >= 0.9 else "FAIL"
        print(f"  {cand:<6}  {sh['selfmatch_rate']:>6.2f}  "
              f"{str(sh['median_r_splithalves']):>10}  {ok}")

    any_fail_identifiability = any(
        sh["selfmatch_rate"] < 0.9
        for sh in list(splithalves_a.values()) + list(splithalves_b.values())
    )

    identifiability = {
        "group_A": splithalves_a,
        "group_B": splithalves_b,
        "threshold_selfmatch_rate": 0.9,
        "any_fail": any_fail_identifiability,
    }
    (OUT_DIR_ANAL / "identifiability.json").write_text(
        json.dumps(identifiability, indent=2, ensure_ascii=False)
    )

    # 5. Candidate-candidate profile correlations
    matrix_a = build_profile_matrix(baseline_records, "A")
    matrix_b = build_profile_matrix(baseline_records, "B")
    group_a_inds = [f"{c}_A" for c in ALL_CANDIDATES]
    group_b_inds = [f"{c}_B" for c in ALL_CANDIDATES]
    corr_a = compute_candidate_corr_matrix(matrix_a, group_a_inds)
    corr_b = compute_candidate_corr_matrix(matrix_b, group_b_inds)

    # ── Save env log ──────────────────────────────────────────────────────────
    if not args.dry_run:
        env_log = build_env_log(
            tok, model, SCENARIOS_CSV, massive_dims, label_token_table, alpha
        )
        (OUT_DIR_RAW / "env_log.json").write_text(
            json.dumps(env_log, indent=2, ensure_ascii=False)
        )
        print("\nSaved env_log.json")

    # ── Summary counts ────────────────────────────────────────────────────────
    n_total  = len(ACTIVE_INDICATORS)   # 15
    n_valid  = sum(1 for r in validity_rows if r.get("valid"))
    n_med_ok = sum(1 for v in validation_results.values() if v.get("passed"))
    n_rel_ok = sum(
        1 for r in rel_rows
        if r["r_SB_median"] != "nan"
        and not math.isnan(float(r["r_SB_median"]))
        and float(r["r_SB_median"]) >= 0.70
    )
    n_diag_ok = sum(1 for v in diagonal_ok.values() if v)
    overall_decision = (
        "SWITCH_TO_CHAT"
        if any_fail_identifiability
        else "CONTINUE_PLAIN_TEXT"
    )

    # ── Full report ───────────────────────────────────────────────────────────
    report = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "prompt_format": "plain_text",
        "summary": {
            "n_active_indicators": n_total,
            "n_valid": n_valid,
            "n_medium_pass": n_med_ok,
            "n_reliable_rSB_ge070": n_rel_ok,
            "n_selectivity_diag_ok": n_diag_ok,
            "any_identifiability_fail": any_fail_identifiability,
            "overall_decision": overall_decision,
        },
        "massive_dims_plain": massive_dims,
        "borderline_dims_plain": borderline_dims,
        "alpha": float(alpha),
        "label_token_table": label_token_table,
        "validity_table": [
            {
                "indicator": r["indicator"],
                "direction": r["expected_direction"],
                "raw_delta": r.get("raw_delta", "nan"),
                "d": r["d_signed"],
                "ci_95": f"[{r.get('ci_lo_95','nan')}, {r.get('ci_hi_95','nan')}]",
                "valid": r["valid"],
            }
            for r in validity_rows
        ],
        "reliability_table": [
            {
                "indicator": r["indicator"],
                "r_SB_median": r["r_SB_median"],
                "adopted": r.get("adopted", False),
                "medium_pass": r.get("medium_validation_pass", False),
            }
            for r in rel_rows
        ],
        "identifiability": identifiability,
        "candidate_corr_A": corr_a,
        "candidate_corr_B": corr_b,
    }
    report_path = OUT_DIR_ANAL / "format_check_report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False))

    # ── Print summary ─────────────────────────────────────────────────────────
    print(f"\n{'='*55}")
    print(f"FORMAT CHECK v1 SUMMARY (plain-text, 15 indicators)")
    print(f"{'='*55}")
    print(f"Validity (CI excl 0):  {n_valid}/{n_total}")
    print(f"Medium baseline pass:  {n_med_ok}/{n_total}")
    print(f"Reliability r_SB≥.70:  {n_rel_ok}/{n_total}")
    print(f"Selectivity diag OK:   {n_diag_ok}/{n_total}")
    print(f"Identifiability fail:  {any_fail_identifiability}")
    print(f"→ Decision:            {overall_decision}")
    print(f"\nMassive dims (plain):  {massive_dims}")
    print(f"Borderline dims:       {borderline_dims}")
    print(f"Alpha:                 {alpha:.4f}")
    print(f"\nReport: {report_path}")
    print(f"All outputs: {OUT_DIR_RAW.parent}")


if __name__ == "__main__":
    main()
