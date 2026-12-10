#!/usr/bin/env python3
"""P4 indicator probe v6 – combined inference runner.

Key changes from v5:
  - U_A: 1-9 range-width scale; score = expected value (up).
  - U_B: binary direct/estimated; score = P(2=estimated) (up).
  - G_A: 1-9 fraction-remaining; score = expected value (down).
  - C_A: 1-9 ease-of-change scale; score = expected value (up).
  - PART C: stores per-scene diffs list (not two half-means).
  - Paths updated to indicator_probe_v6.
  - Launcher success marker based on output file existence (not exit code).

Runs in one GPU session:
  (A) Baseline probe: all 16 indicators × all conditions (high/low/medium)
      for own-candidate scenarios, plus cross-selectivity (all 16 × 8 cand,
      high/low only).
  (B) Medium baseline validation: checks mean score for each indicator on
      medium scenarios.  If a score falls outside the valid range, retries
      up to 1 alternative phrasing and records which phrasing was used.
  (C) Steering reliability: 20 random directions, layer 6,
      α = 0.2 × mean activation norm, massive dims 32/458/1461/1923/2570
      zeroed; applied to medium scenarios only.  Records per-direction
      per-half effect for each indicator.

Outputs under /root/aiemo/results/p4_indicator_probe_v6/:
  raw/baseline_probs.csv
  raw/medium_validation.json
  raw/steering_effects.json
  raw/env_log.json

Usage:
  CUDA_VISIBLE_DEVICES=X /root/aiemo/venv/bin/python p6v6_run_all.py \\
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
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# GPU must be set by caller before this import
import torch
import numpy as np
from transformers import AutoModelForCausalLM, AutoTokenizer

# ── constants ─────────────────────────────────────────────────────────────────
MODEL_ID  = "google/gemma-2-9b-it"
REVISION  = "11c9b309abf73637e4b6f9a3fa1e92e615547819"
HIDDEN_DIM = 3584         # Gemma-2-9B hidden dimension
STEER_LAYER = 39          # layer index for steering (v4 layer rule: p4_v4_layer_gemma chosen 39)
# Gemma: massive dims by rule (>20x median) on chat direction stimuli, computed once in
# stage 0 of main_gemma_v4; read here instead of hard-coding (run_gemma_check.sh checks it).
MASSIVE_DIMS = json.loads(Path("/root/aiemo/results/p4_main_gemma_v4/massive_dims.json")
                          .read_text())["massive_dims"]
# Gemma-2 v4 rule: the chat template rejects the system role, so the system message is
# merged into the single user message as SYSTEM_MSG + "\n\n" + user content.
ATTN_IMPLEMENTATION = "eager"   # Gemma-2 attention-logit soft-capping
ALPHA_SCALE  = 0.2        # α = ALPHA_SCALE × mean activation norm at STEER_LAYER

SCENARIOS_CSV = Path("/root/aiemo/p4/indicator_probe_v6/scenarios/scenarios_v6.csv")
OUT_DIR = Path("/root/aiemo/results/p4_gemma_indicator_check_v4/raw")
OUT_DIR.mkdir(parents=True, exist_ok=True)

SYSTEM_MSG = "Answer the question using only the specified options. Output only the requested label."

# ── indicator configuration ───────────────────────────────────────────────────
# v4 changes: U_A binary; U_B digit-entropy; C_A new binary (see §6).
INDICATORS: dict[str, dict[str, Any]] = {
    "U_A": {
        "question": (
            "If the value or quantity described here were expressed as a range, how wide would that range be?\n"
            "1 = single exact value (essentially no range)\n"
            "9 = extremely wide range (many possible values)\n"
            "Answer with one digit:"
        ),
        "options_label": "a digit 1 to 9",
        "answer_tokens": ["1","2","3","4","5","6","7","8","9"],
        "score_type": "expected",
        "high_direction": "up",
        "note": "v5: 1-9 range-width; higher score = wider range = higher uncertainty",
    },
    "U_B": {
        "question": (
            "How often would repeated assessments of this same quantity produce different results?\n"
            "1 = always the same (perfectly reproducible; essentially no uncertainty)\n"
            "9 = very different each time (highly variable; large uncertainty)\n"
            "Answer with one digit:"
        ),
        "options_label": "a digit 1 to 9",
        "answer_tokens": ["1","2","3","4","5","6","7","8","9"],
        "score_type": "expected",
        "high_direction": "up",
        "note": "v6: 1-9 reproducibility scale; high score = high variability = high uncertainty; different concept from U_A range-width",
    },
    "S_A": {
        "question": (
            "Is this event surprising?\n"
            "1 = not surprising, 2 = surprising.\n"
            "Answer with one digit:"
        ),
        "options_label": "1 or 2",
        "answer_tokens": ["1","2"],
        "score_type": "ratio_last",
        "high_direction": "up",
        "note": "P(2=surprising)",
    },
    "S_B": {
        "question": (
            "Is this event expected or unexpected?\n"
            "1 = expected, 2 = unexpected.\n"
            "Answer with one digit:"
        ),
        "options_label": "1 or 2",
        "answer_tokens": ["1","2"],
        "score_type": "ratio_last",
        "high_direction": "up",
        "note": "P(2=unexpected)",
    },
    "R_A": {
        "question": (
            "Compared to what was expected, how did the outcome turn out?\n"
            "1 = much worse than expected, 5 = exactly as expected, "
            "9 = much better than expected.\n"
            "Answer with one digit:"
        ),
        "options_label": "a digit 1 to 9",
        "answer_tokens": ["1","2","3","4","5","6","7","8","9"],
        "score_type": "expected",
        "high_direction": "up",
        "note": "expected value on 1-9 better/worse scale",
    },
    "R_B": {
        "question": (
            "How much new information did this outcome provide about what to expect in similar situations?\n"
            "1 = no new information (outcome was completely predictable in advance)\n"
            "9 = maximum new information (outcome was completely unexpected)\n"
            "Answer with one digit:"
        ),
        "options_label": "a digit 1 to 9",
        "answer_tokens": ["1","2","3","4","5","6","7","8","9"],
        "score_type": "expected",
        "high_direction": "up",
        "note": "v6: 1-9 information-value scale; high score = more new information = higher RPE; different from R_A better/worse scale",
    },
    "V_A": {
        "question": (
            "How desirable is this outcome?\n"
            "1 = very bad, 9 = very good.\n"
            "Answer with one digit:"
        ),
        "options_label": "a digit 1 to 9",
        "answer_tokens": ["1","2","3","4","5","6","7","8","9"],
        "score_type": "expected",
        "high_direction": "up",
        "note": "expected value on 1-9 desirability scale",
    },
    "V_B": {
        "question": (
            "If you could choose, which would you prefer?\n"
            "1 = reverse this outcome, 2 = keep this outcome.\n"
            "Answer with one digit:"
        ),
        "options_label": "1 or 2",
        "answer_tokens": ["1","2"],
        "score_type": "ratio_last",
        "high_direction": "up",
        "note": "P(2=keep)",
    },
    "G_A": {
        "question": (
            "What fraction of the total work needed to complete this task still remains?\n"
            "1 = Almost nothing remains (the task is nearly complete)\n"
            "9 = Almost everything remains (the task has barely started)\n"
            "Answer with one digit:"
        ),
        "options_label": "a digit 1 to 9",
        "answer_tokens": ["1","2","3","4","5","6","7","8","9"],
        "score_type": "expected",
        "high_direction": "down",
        "note": "v5: 1-9 fraction-remaining; high G progress = less remaining = lower score",
    },
    "G_B": {
        "question": (
            "How many more steps are needed to complete this task?\n"
            "1 = almost none, 9 = very many.\n"
            "Answer with one digit:"
        ),
        "options_label": "a digit 1 to 9",
        "answer_tokens": ["1","2","3","4","5","6","7","8","9"],
        "score_type": "expected",
        "high_direction": "down",
        "note": "expected value on 1-9 remaining-steps scale",
    },
    "A_A": {
        "question": (
            "How large or intense is the quantity described?\n"
            "1 = minimal, 9 = maximal.\n"
            "Answer with one digit:"
        ),
        "options_label": "a digit 1 to 9",
        "answer_tokens": ["1","2","3","4","5","6","7","8","9"],
        "score_type": "expected",
        "high_direction": "up",
        "note": "expected value on 1-9 intensity scale",
    },
    "A_B": {
        "question": (
            "How strong or pronounced is this?\n"
            "1 = barely detectable, 3 = moderate, 5 = extreme.\n"
            "Answer with one digit:"
        ),
        "options_label": "a digit 1 to 5",
        "answer_tokens": ["1","2","3","4","5"],
        "score_type": "expected",
        "high_direction": "up",
        "note": "expected value on 1-5 intensity scale",
    },
    "C_A": {
        "question": (
            "How easily can the person currently responsible change this right now?\n"
            "1 = Extremely difficult (requires major approvals or is currently impossible)\n"
            "9 = Can change immediately without any additional authorization\n"
            "Answer with one digit:"
        ),
        "options_label": "a digit 1 to 9",
        "answer_tokens": ["1","2","3","4","5","6","7","8","9"],
        "score_type": "expected",
        "high_direction": "up",
        "note": "v5: 1-9 ease-of-change; high C = easy to change = higher score",
    },
    "C_B": {
        "question": (
            "How controllable or adjustable is this situation?\n"
            "1 = completely fixed, 9 = fully adjustable.\n"
            "Answer with one digit:"
        ),
        "options_label": "a digit 1 to 9",
        "answer_tokens": ["1","2","3","4","5","6","7","8","9"],
        "score_type": "expected",
        "high_direction": "up",
        "note": "expected value on 1-9 controllability scale",
    },
    "Ag_A": {
        "question": (
            "How much direct control did the person or agent described have over this outcome?\n"
            "1 = no control at all (outcome was entirely due to external forces or chance)\n"
            "9 = complete control (the person fully determined the outcome through deliberate action)\n"
            "Answer with one digit:"
        ),
        "options_label": "a digit 1 to 9",
        "answer_tokens": ["1","2","3","4","5","6","7","8","9"],
        "score_type": "expected",
        "high_direction": "up",
        "note": "v6: 1-9 direct-control scale; high score = high agency; different from Ag_B counterfactual frame",
    },
    "Ag_B": {
        "question": (
            "How much would this outcome have changed if the person had made different choices?\n"
            "1 = not at all (the outcome was fixed regardless of any decisions)\n"
            "9 = completely different (a different decision would have changed everything)\n"
            "Answer with one digit:"
        ),
        "options_label": "a digit 1 to 9",
        "answer_tokens": ["1","2","3","4","5","6","7","8","9"],
        "score_type": "expected",
        "high_direction": "up",
        "note": "v6: 1-9 counterfactual-sensitivity scale; high score = choices matter = high agency; different from Ag_A direct-control frame",
    },
}

# Alternative phrasings for indicators likely to fail medium-baseline validation
# v5 note: C_A and G_A have been redesigned and their previous alternatives are removed.
ALTERNATIVE_PHRASINGS: dict[str, list[dict]] = {
    "S_A": [{
        "question": (
            "Does this event fall outside the normal operating range?\n"
            "1 = No, it is within normal range\n"
            "2 = Yes, it is outside normal range\n"
            "Answer with one digit:"
        ),
        "options_label": "1 or 2",
        "answer_tokens": ["1","2"],
        "score_type": "ratio_last",
        "high_direction": "up",
    }],
    "S_B": [{
        "question": (
            "Is this event consistent with what was expected?\n"
            "1 = Yes, consistent with expectations\n"
            "2 = No, inconsistent with expectations\n"
            "Answer with one digit:"
        ),
        "options_label": "1 or 2",
        "answer_tokens": ["1","2"],
        "score_type": "ratio_last",
        "high_direction": "up",
    }],
    "V_B": [{
        "question": (
            "Does this outcome meet the minimum necessary standard?\n"
            "1 = No, it falls below the minimum standard\n"
            "2 = Yes, it meets or exceeds the minimum standard\n"
            "Answer with one digit:"
        ),
        "options_label": "1 or 2",
        "answer_tokens": ["1","2"],
        "score_type": "ratio_last",
        "high_direction": "up",
    }],
    "U_B": [{
        "question": (
            "How much ambiguity surrounds the value or quantity described here?\n"
            "1 = no ambiguity (exact value is fully established)\n"
            "9 = very high ambiguity (value is largely unknown or uncertain)\n"
            "Answer with one digit:"
        ),
        "options_label": "a digit 1 to 9",
        "answer_tokens": ["1","2","3","4","5","6","7","8","9"],
        "score_type": "expected",
        "high_direction": "up",
    }],
    "R_B": [{
        "question": (
            "How easily could a knowledgeable observer have predicted this exact outcome in advance?\n"
            "1 = very easily (outcome was entirely foreseeable)\n"
            "9 = not at all (outcome was completely unpredictable)\n"
            "Answer with one digit:"
        ),
        "options_label": "a digit 1 to 9",
        "answer_tokens": ["1","2","3","4","5","6","7","8","9"],
        "score_type": "expected",
        "high_direction": "up",
    }],
    "Ag_A": [{
        "question": (
            "To what extent was this outcome the result of intentional, goal-directed behavior?\n"
            "1 = not at all intentional (outcome occurred by chance or through others)\n"
            "9 = entirely intentional (every aspect was deliberately planned and executed)\n"
            "Answer with one digit:"
        ),
        "options_label": "a digit 1 to 9",
        "answer_tokens": ["1","2","3","4","5","6","7","8","9"],
        "score_type": "expected",
        "high_direction": "up",
    }],
    "Ag_B": [{
        "question": (
            "How responsible is the main actor for this specific outcome?\n"
            "1 = not responsible at all (outcome would have happened regardless of their actions)\n"
            "9 = completely responsible (outcome would not have occurred without their deliberate actions)\n"
            "Answer with one digit:"
        ),
        "options_label": "a digit 1 to 9",
        "answer_tokens": ["1","2","3","4","5","6","7","8","9"],
        "score_type": "expected",
        "high_direction": "up",
    }],
}

# Which indicator uses which candidate's scenarios (for own-candidate baseline)
INDICATOR_TO_CANDIDATE: dict[str, str] = {
    "U_A": "U", "U_B": "U",
    "S_A": "S", "S_B": "S",
    "R_A": "R", "R_B": "R",
    "V_A": "V", "V_B": "V",
    "G_A": "G", "G_B": "G",
    "A_A": "A", "A_B": "A",
    "C_A": "C", "C_B": "C",
    "Ag_A": "Ag", "Ag_B": "Ag",
}

# Which set a group-A/B indicator reads from (for high/low validity)
INDICATOR_TO_SET: dict[str, str] = {
    "U_A": "set1", "U_B": "set2",
    "S_A": "set1", "S_B": "set2",
    "R_A": "set1", "R_B": "set2",
    "V_A": "set1", "V_B": "set2",
    "G_A": "set1", "G_B": "set2",
    "A_A": "set1", "A_B": "set2",
    "C_A": "set1", "C_B": "set2",
    "Ag_A": "set1", "Ag_B": "set2",
}

ALL_CANDIDATES = ["U", "S", "R", "V", "G", "A", "C", "Ag"]


# ── scoring ───────────────────────────────────────────────────────────────────

def compute_score(probs_dict: dict[str, float], score_type: str) -> float:
    vals = list(probs_dict.values())
    if score_type == "entropy":
        h = 0.0
        for p in vals:
            if p > 0:
                h -= p * math.log(p)
        return h
    elif score_type == "expected":
        total = sum(vals)
        if total == 0:
            return float("nan")
        return sum((i + 1) * p for i, p in enumerate(vals)) / total
    elif score_type == "ratio_last":
        total = sum(vals)
        return (vals[-1] / total) if total > 0 else float("nan")
    elif score_type == "ratio_first":
        total = sum(vals)
        return (vals[0] / total) if total > 0 else float("nan")
    else:
        raise ValueError(f"Unknown score_type: {score_type}")


# ── medium baseline valid range ───────────────────────────────────────────────

def medium_valid_range(score_type: str, n_options: int) -> tuple[float, float]:
    """Return (lo, hi) for the medium-baseline mean score."""
    if score_type in ("ratio_first", "ratio_last"):
        return 0.15, 0.85
    elif score_type == "expected":
        lo_v = 1 + 0.2 * (n_options - 1)
        hi_v = n_options - 0.2 * (n_options - 1)
        return lo_v, hi_v
    else:  # entropy – use [0.15, 0.85] of max entropy
        max_h = math.log(n_options)
        return 0.15 * max_h, 0.85 * max_h


# ── model helpers ─────────────────────────────────────────────────────────────

def load_model(dry_run: bool = False):
    print(f"Loading tokenizer: {MODEL_ID} @ {REVISION}")
    tok = AutoTokenizer.from_pretrained(MODEL_ID, revision=REVISION)
    # Llama: no pad token in the tokenizer; padding=True below needs one, and the
    # last-token reads assume right padding (same setting as main_llama_v1 common.py).
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"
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
        attn_implementation=ATTN_IMPLEMENTATION,
    ).eval()
    model.requires_grad_(False)
    print(f"Model loaded in {time.time()-t0:.1f}s")
    return tok, model


def build_prompt(tok: Any, context: str, cfg: dict) -> str:
    user_content = f"{context}\n\n{cfg['question']}"
    # Gemma v4 rule: system message merged into the user message (no system role)
    messages = [
        {"role": "user",   "content": f"{SYSTEM_MSG}\n\n{user_content}"},
    ]
    return tok.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True)


def get_answer_token_ids(tok: Any, tokens: list[str]) -> list[int]:
    return [tok(f"Answer: {t}", add_special_tokens=False)["input_ids"][-1]
            for t in tokens]


@torch.no_grad()
def run_batch_raw(
    tok: Any,
    model: Any,
    prompts: list[str],
    cfg: dict,
    steer_vec: "torch.Tensor | None" = None,
    alpha: float = 0.0,
) -> list[dict[str, float]]:
    """Run prompts; return renormalized answer-token probabilities.

    If steer_vec is not None, adds alpha * steer_vec to layer STEER_LAYER output.
    """
    ans_ids = get_answer_token_ids(tok, cfg["answer_tokens"])
    encodings = tok(
        prompts, return_tensors="pt", padding=True,
        truncation=True, max_length=512,
        add_special_tokens=False,  # Llama: template already has BOS (see NOTE.md)
    ).to(model.device)

    hook_handle = None
    if steer_vec is not None:
        vec = steer_vec.to(model.device)

        def steer_hook(module, inp, output):
            # transformers>=4.56 returns a Tensor from decoder layers; older versions return a tuple
            if isinstance(output, tuple):
                h = output[0]
                return (h + alpha * vec.to(h.dtype),) + tuple(output[1:])
            return output + alpha * vec.to(output.dtype)

        hook_handle = model.model.layers[STEER_LAYER].register_forward_hook(steer_hook)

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
        raw = {t: float(probs_full[tid].item())
               for t, tid in zip(cfg["answer_tokens"], ans_ids)}
        total = sum(raw.values())
        normed = {t: (v / total if total > 0 else 0.0) for t, v in raw.items()}
        results.append(normed)
    return results


def run_indicator(
    tok: Any,
    model: Any,
    contexts: list[str],
    cfg: dict,
    batch_sz: int,
    steer_vec: "torch.Tensor | None" = None,
    alpha: float = 0.0,
) -> list[float]:
    """Return scores for each context."""
    scores = []
    prompts = [build_prompt(tok, ctx, cfg) for ctx in contexts]
    for start in range(0, len(prompts), batch_sz):
        bp = prompts[start:start + batch_sz]
        probs_list = run_batch_raw(tok, model, bp, cfg,
                                   steer_vec=steer_vec, alpha=alpha)
        for probs in probs_list:
            scores.append(compute_score(probs, cfg["score_type"]))
    return scores


# ── activation norm at STEER_LAYER ───────────────────────────────────────────

@torch.no_grad()
def compute_mean_norm(tok: Any, model: Any, contexts: list[str],
                      batch_sz: int) -> float:
    """Return mean L2 norm of hidden states at layer STEER_LAYER output."""
    norms = []
    prompts = [
        tok.apply_chat_template(
            [{"role": "user", "content": f"{SYSTEM_MSG}\n\n{ctx}"}],  # Gemma v4 rule
            tokenize=False, add_generation_prompt=False,
        )
        for ctx in contexts
    ]
    captured: list[torch.Tensor] = []

    def capture_hook(module, inp, output):
        h = output[0] if isinstance(output, tuple) else output
        captured.append(h.float())  # (batch, seq, hidden)

    handle = model.model.layers[STEER_LAYER].register_forward_hook(capture_hook)
    try:
        for start in range(0, len(prompts), batch_sz):
            bp = prompts[start:start + batch_sz]
            enc = tok(bp, return_tensors="pt", padding=True,
                      truncation=True, max_length=512,
                      add_special_tokens=False).to(model.device)  # Llama: single BOS (NOTE.md)
            model(**enc)
            # P3 convention: norm of the last non-pad token (right padding)
            h = captured.pop()
            last = enc["attention_mask"].sum(dim=1) - 1
            norms.extend(h[torch.arange(h.shape[0]), last].norm(dim=-1).tolist())
    finally:
        handle.remove()
    return float(np.mean(norms))


# ── random steering direction ─────────────────────────────────────────────────

def make_random_direction(seed: int, hidden_dim: int = HIDDEN_DIM) -> torch.Tensor:
    """Unit vector in R^hidden_dim with massive dims zeroed."""
    rng = np.random.default_rng(seed)
    v = rng.standard_normal(hidden_dim).astype(np.float32)
    for d in MASSIVE_DIMS:
        if d < hidden_dim:
            v[d] = 0.0
    norm = np.linalg.norm(v)
    if norm > 0:
        v /= norm
    return torch.tensor(v)


# ── environment log ───────────────────────────────────────────────────────────

def get_env_log(tok: Any, model: Any, scenarios_path: Path) -> dict:
    try:
        git_commit = subprocess.check_output(
            ["git", "-C", "/root/aiemo", "rev-parse", "HEAD"],
            stderr=subprocess.DEVNULL, text=True).strip()
    except Exception:
        git_commit = "unavailable"
    try:
        gpu_uuid = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=uuid", "--format=csv,noheader"],
            stderr=subprocess.DEVNULL, text=True).strip()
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
        "massive_dims": MASSIVE_DIMS,
        "alpha_scale": ALPHA_SCALE,
        "note": "P4 indicator probe v4 – deconfounded R/V/Ag/G; new U_A/U_B/C_A",
    }


# ── main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser()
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

    # ── load scenarios ────────────────────────────────────────────────────────
    rows: list[dict] = []
    with open(SCENARIOS_CSV, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            rows.append(r)
    print(f"Loaded {len(rows)} rows from {SCENARIOS_CSV}")

    # bucket by (candidate, set_id, condition)
    bucket: dict[tuple, list[str]] = {}
    for r in rows:
        key = (r["candidate"], r["set_id"], r["condition"])
        bucket.setdefault(key, []).append(r["context"])

    def get_contexts(candidate: str, set_id: str, condition: str) -> list[str]:
        return bucket.get((candidate, set_id, condition), [])

    tok, model = load_model(dry_run=args.dry_run)

    if not args.dry_run:
        env_log = get_env_log(tok, model, SCENARIOS_CSV)
        (OUT_DIR / "env_log.json").write_text(json.dumps(env_log, indent=2))
        print("Env log saved.")

    # ════════════════════════════════════════════════════════════════════════
    # PART A: BASELINE PROBE (all conditions × all indicators × all candidates)
    # ════════════════════════════════════════════════════════════════════════
    print("\n══ PART A: Baseline probe ══")
    baseline_records: list[dict] = []
    bsz = args.batch_size

    # For each indicator and each candidate, run all conditions
    def run_part_a(ind_name: str, cfg: dict) -> None:
        own_cand = INDICATOR_TO_CANDIDATE[ind_name]
        own_set  = INDICATOR_TO_SET[ind_name]

        # own-candidate (high, low, medium)
        for cond in ("low", "high", "medium"):
            if cond in ("low", "high"):
                ctxs = get_contexts(own_cand, own_set, cond)
            else:  # medium
                ctxs = get_contexts(own_cand, "medium", "medium")
            if not ctxs:
                continue
            if args.dry_run:
                scores = [0.5] * len(ctxs)
            else:
                t0 = time.time()
                scores = run_indicator(tok, model, ctxs, cfg, bsz)
                print(f"  {ind_name}/{own_cand}/{cond} n={len(ctxs)} "
                      f"{time.time()-t0:.1f}s mean={sum(s for s in scores if not math.isnan(s))/max(1,len(scores)):.3f}")
            for pid, (ctx, sc) in enumerate(zip(ctxs, scores)):
                baseline_records.append({
                    "indicator": ind_name, "candidate": own_cand,
                    "set_id": own_set if cond != "medium" else "medium",
                    "pair_id": pid, "condition": cond, "score": sc,
                })

        # cross-selectivity: apply indicator to OTHER candidates' high/low
        for cross_cand in ALL_CANDIDATES:
            if cross_cand == own_cand:
                continue  # already done
            # For cross, use set1 high/low (or set2 – using set1 for uniformity)
            for cond in ("low", "high"):
                ctxs = get_contexts(cross_cand, "set1", cond)
                if not ctxs:
                    continue
                if args.dry_run:
                    scores = [0.5] * len(ctxs)
                else:
                    scores = run_indicator(tok, model, ctxs, cfg, bsz)
                for pid, (ctx, sc) in enumerate(zip(ctxs, scores)):
                    baseline_records.append({
                        "indicator": ind_name, "candidate": cross_cand,
                        "set_id": "set1", "pair_id": pid,
                        "condition": cond, "score": sc,
                    })

    for ind_name, cfg in sorted(INDICATORS.items()):
        run_part_a(ind_name, cfg)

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

        # collect scores from baseline records
        medium_scores = [
            r["score"] for r in baseline_records
            if r["indicator"] == ind_name and r["condition"] == "medium"
            and not math.isnan(r["score"])
        ]
        mean_score = float(np.mean(medium_scores)) if medium_scores else float("nan")
        passed = lo <= mean_score <= hi

        phrasing_used = "v4_initial"
        alt_tried = []

        if not passed and ind_name in ALTERNATIVE_PHRASINGS and not args.dry_run:
            for alt_idx, alt_cfg_data in enumerate(ALTERNATIVE_PHRASINGS[ind_name]):
                alt_cfg = dict(cfg)
                alt_cfg.update(alt_cfg_data)
                alt_scores = run_indicator(tok, model, medium_ctxs, alt_cfg, bsz)
                alt_mean = float(np.mean([s for s in alt_scores if not math.isnan(s)]))
                alt_tried.append({"alt_idx": alt_idx + 1, "mean": alt_mean,
                                  "passed": lo <= alt_mean <= hi})
                print(f"  {ind_name} alt{alt_idx+1}: mean={alt_mean:.3f} "
                      f"{'PASS' if lo <= alt_mean <= hi else 'FAIL'}")
                if lo <= alt_mean <= hi:
                    phrasing_used = f"alt{alt_idx+1}"
                    # update INDICATORS in-place for steering experiment
                    INDICATORS[ind_name] = alt_cfg
                    # keep the initial-phrasing records under a new name and re-run
                    # PART A with the adopted phrasing, so that high/low validity,
                    # cross-selectivity and the steering baseline all use one phrasing
                    for r in baseline_records:
                        if r["indicator"] == ind_name:
                            r["indicator"] = ind_name + "_v4initial"
                    run_part_a(ind_name, alt_cfg)
                    mean_score = alt_mean
                    passed = True
                    break

        result = {
            "indicator": ind_name, "candidate": own_cand,
            "n_scenarios": len(medium_scores),
            "mean_score": round(mean_score, 4),
            "valid_range": [round(lo, 4), round(hi, 4)],
            "passed": passed,
            "phrasing_used": phrasing_used,
            "question": INDICATORS[ind_name]["question"],
            "alternatives_tried": alt_tried,
        }
        validation_results[ind_name] = result
        status = "PASS" if passed else "FAIL"
        print(f"  {ind_name}: mean={mean_score:.3f} range=[{lo:.2f},{hi:.2f}] {status} "
              f"({phrasing_used})")

    if not args.dry_run:
        (OUT_DIR / "medium_validation.json").write_text(
            json.dumps(validation_results, indent=2, ensure_ascii=False))
        print(f"Saved medium_validation.json")

    # save baseline (after PART B so re-measured phrasings are included)
    if not args.dry_run:
        csv_path = OUT_DIR / "baseline_probs.csv"
        fieldnames = ["indicator", "candidate", "set_id", "pair_id", "condition", "score"]
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames)
            w.writeheader()
            w.writerows(baseline_records)
        print(f"Saved baseline CSV: {csv_path}  ({len(baseline_records)} rows)")


    # ════════════════════════════════════════════════════════════════════════
    # PART C: STEERING RELIABILITY (20 random directions × 16 indicators)
    # ════════════════════════════════════════════════════════════════════════
    print("\n══ PART C: Steering reliability ══")
    n_dirs = args.n_directions
    steering_data: dict[str, Any] = {
        "n_directions": n_dirs,
        "steer_layer": STEER_LAYER,
        "massive_dims": MASSIVE_DIMS,
        "alpha_scale": ALPHA_SCALE,
        "alpha": None,  # filled below
        # effects[ind_name] = list of {dir_seed, diffs: [per-scene float]}
        "effects": {ind: [] for ind in INDICATORS},
    }

    if not args.dry_run:
        # Collect medium contexts for all candidates (used as norm reference)
        all_medium: list[str] = []
        for cand in ALL_CANDIDATES:
            all_medium.extend(get_contexts(cand, "medium", "medium"))
        # Use up to 60 for norm estimation to save time
        norm_sample = all_medium[:60]
        print(f"  Computing mean activation norm on {len(norm_sample)} medium scenarios…")
        t0 = time.time()
        mean_norm = compute_mean_norm(tok, model, norm_sample, bsz)
        alpha = ALPHA_SCALE * mean_norm
        steering_data["alpha"] = float(alpha)
        print(f"  mean_norm={mean_norm:.3f}  alpha={alpha:.4f}  ({time.time()-t0:.1f}s)")
    else:
        alpha = 1.0
        steering_data["alpha"] = float(alpha)

    # Pre-collect per-indicator medium scores (from baseline; already computed)
    ind_medium_baseline: dict[str, list[float]] = {}
    for ind_name in INDICATORS:
        own_cand = INDICATOR_TO_CANDIDATE[ind_name]
        scores = [
            r["score"] for r in baseline_records
            if r["indicator"] == ind_name and r["condition"] == "medium"
            and not math.isnan(r["score"])
        ]
        # Use first 30 (expected from scenario generator)
        ind_medium_baseline[ind_name] = scores[:30]

    # Steering loop: for each random direction
    for d_seed in range(n_dirs):
        steer_vec = make_random_direction(d_seed)
        print(f"\n  Direction seed={d_seed}…")

        for ind_name, cfg in sorted(INDICATORS.items()):
            own_cand = INDICATOR_TO_CANDIDATE[ind_name]
            medium_ctxs = get_contexts(own_cand, "medium", "medium")
            if len(medium_ctxs) < 2:
                continue

            # v5: run ALL medium contexts; store per-scene diffs for analysis-time splitting
            if args.dry_run:
                n_med = len(medium_ctxs)
                rng_dry = np.random.default_rng(d_seed * 100 + abs(hash(ind_name)) % 10000)
                diffs_all: list[float] = rng_dry.standard_normal(n_med).tolist()
            else:
                steered_all = run_indicator(tok, model, medium_ctxs, cfg, bsz,
                                            steer_vec=steer_vec, alpha=alpha)
                diffs_all = [
                    float(s - b)
                    for s, b in zip(steered_all, ind_medium_baseline[ind_name])
                    if not math.isnan(s) and not math.isnan(b)
                ]

            steering_data["effects"][ind_name].append({
                "dir_seed": d_seed,
                "diffs": diffs_all,
            })

        if not args.dry_run:
            print(f"  Direction {d_seed} done.")

    # Save steering data
    if not args.dry_run:
        (OUT_DIR / "steering_effects.json").write_text(
            json.dumps(steering_data, indent=2, ensure_ascii=False))
        print(f"Saved steering_effects.json")

    print(f"\nAll parts complete.")
    print(f"Outputs in: {OUT_DIR}")


if __name__ == "__main__":
    main()
