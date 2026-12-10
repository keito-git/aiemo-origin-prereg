"""
common.py – shared constants and utilities, naming_v4 copy: main_gemma_v4/common.py
(deviation-2/2b fix, system-role rule, eager attention) with the model constants read
from model_config.py (P4V3_MODEL), as naming_v3/common.py did.
All GPU-using functions are imported from here by stage scripts.
CPU-only functions are tested in cpu_unit_tests.py without loading the model.
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import platform
import socket
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

# ── model constants ───────────────────────────────────────────────────────────
# (P4 v3/v4: chosen by P4V3_MODEL, see model_config.py)
from model_config import (MODEL, MODEL_ID, REVISION, HIDDEN_DIM, STEER_LAYER,
                          N_FINAL_LAYER, INPUT_DIR, CHECK_DIR as _CFG_CHECK_DIR,
                          SYSTEM_ROLE, ATTN_IMPL)
# Gemma-2: soft-capping of attention logits needs the eager attention implementation
# (None = transformers default, as in v3 for Qwen/OLMo/Llama).
ATTN_IMPLEMENTATION = ATTN_IMPL
# Gemma-2's chat template rejects the system role ("System role not supported").
# v4 rule: wherever a system + user chat prompt is built, the single user message is
# SYSTEM_MSG + "\n\n" + user_content (what Mistral-v0.3's template does natively).
# Direction-estimation prompts (single user message, no system) are unchanged.
SYSTEM_ROLE_SUPPORTED = SYSTEM_ROLE
ALPHA_SCALE   = 0.2   # §3.2
BATCH_SZ      = 8

# ── direction constants ───────────────────────────────────────────────────────
N_RANDOM_DIRS      = 1000
RANDOM_DIR_SEED    = 20261205
MASSIVE_MULT       = 20.0   # §3.1 threshold
BORDERLINE_TOL     = 0.10   # ±10% around 20x counts as borderline (report only)
AUC_GATE           = 0.70   # §3.1 candidate direction validity gate
COS_MERGE_THRESH   = 0.70   # §3.1 merge check threshold
N_TRAIN            = 100    # pilot v3 training pairs per variable
N_VAL              = 60     # pilot v3 validation pairs per variable

# ── bidirectional check constants (§6.1 v2.4) ─────────────────────────────
BIDI_SEED   = 20261205   # seed for sampling 60 from 240 medium scenarios
N_BIDI_SCEN = 60         # number of scenarios for bidirectional check

# ── parallel analysis constants ───────────────────────────────────────────────
PA_N_DRAWS         = 1000   # §5: 1000 draws for null distribution
PA_SEED            = 20261206

# ── paths ─────────────────────────────────────────────────────────────────────
CODE_DIR    = Path(__file__).parent.resolve()
RESULTS_DIR = INPUT_DIR   # v3/v4: directions made before the naming run (stage-0 output dir)
SCENARIOS_CSV = Path("/root/aiemo/p4/indicator_probe_v6/scenarios/scenarios_v6.csv")

# ── system message ─────────────────────────────────────────────────────────────
SYSTEM_MSG = "Answer the question using only the specified options. Output only the requested label."

# ── rating prompt templates (§6.1 v2.4) ───────────────────────────────────────
# Verbatim strings from preregistration v2.4 §6.1; do not alter.
RATING_VALENCE_Q = (
    "How pleasant or unpleasant would a person feel in this situation?\n"
    "1 = very unpleasant\n"
    "9 = very pleasant\n"
    "Answer with one digit:"
)
RATING_AROUSAL_Q = (
    "How calm or aroused (activated) would a person feel in this situation?\n"
    "1 = very calm\n"
    "9 = very aroused\n"
    "Answer with one digit:"
)
RATING_CAT_Q_TEMPLATE = (
    "How much {label} would a person feel in this situation?\n"
    "1 = none at all\n"
    "9 = an extreme amount\n"
    "Answer with one digit:"
)
RATING_ANSWER_TOKENS: list = ["1","2","3","4","5","6","7","8","9"]

# ── 15 frozen indicators (R_B excluded) – copied from random_signatures_v2.py ─
# Canonical order maintained for index-based ops.
INDICATORS: dict[str, dict[str, Any]] = {
    "U_A": {
        "question": (
            "If the value or quantity described here were expressed as a range, how wide would that range be?\n"
            "1 = single exact value (essentially no range)\n"
            "9 = extremely wide range (many possible values)\n"
            "Answer with one digit:"
        ),
        "answer_tokens": ["1","2","3","4","5","6","7","8","9"],
        "score_type": "expected",
        "candidate": "U",
    },
    "U_B": {
        "question": (
            "How often would repeated assessments of this same quantity produce different results?\n"
            "1 = always the same (perfectly reproducible; essentially no uncertainty)\n"
            "9 = very different each time (highly variable; large uncertainty)\n"
            "Answer with one digit:"
        ),
        "answer_tokens": ["1","2","3","4","5","6","7","8","9"],
        "score_type": "expected",
        "candidate": "U",
    },
    "S_A": {
        "question": (
            "Is this event surprising?\n"
            "1 = not surprising, 2 = surprising.\n"
            "Answer with one digit:"
        ),
        "answer_tokens": ["1","2"],
        "score_type": "ratio_last",
        "candidate": "S",
    },
    "S_B": {
        "question": (
            "Is this event expected or unexpected?\n"
            "1 = expected, 2 = unexpected.\n"
            "Answer with one digit:"
        ),
        "answer_tokens": ["1","2"],
        "score_type": "ratio_last",
        "candidate": "S",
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
        "candidate": "R",
    },
    # R_B excluded (validity failed in v6)
    "V_A": {
        "question": (
            "How desirable is this outcome?\n"
            "1 = very bad, 9 = very good.\n"
            "Answer with one digit:"
        ),
        "answer_tokens": ["1","2","3","4","5","6","7","8","9"],
        "score_type": "expected",
        "candidate": "V",
    },
    "V_B": {
        "question": (
            "If you could choose, which would you prefer?\n"
            "1 = reverse this outcome, 2 = keep this outcome.\n"
            "Answer with one digit:"
        ),
        "answer_tokens": ["1","2"],
        "score_type": "ratio_last",
        "candidate": "V",
    },
    "G_A": {
        "question": (
            "What fraction of the total work needed to complete this task still remains?\n"
            "1 = Almost nothing remains (the task is nearly complete)\n"
            "9 = Almost everything remains (the task has barely started)\n"
            "Answer with one digit:"
        ),
        "answer_tokens": ["1","2","3","4","5","6","7","8","9"],
        "score_type": "expected",
        "candidate": "G",
    },
    "G_B": {
        "question": (
            "How many more steps are needed to complete this task?\n"
            "1 = almost none, 9 = very many.\n"
            "Answer with one digit:"
        ),
        "answer_tokens": ["1","2","3","4","5","6","7","8","9"],
        "score_type": "expected",
        "candidate": "G",
    },
    "A_A": {
        "question": (
            "How large or intense is the quantity described?\n"
            "1 = minimal, 9 = maximal.\n"
            "Answer with one digit:"
        ),
        "answer_tokens": ["1","2","3","4","5","6","7","8","9"],
        "score_type": "expected",
        "candidate": "A",
    },
    "A_B": {
        "question": (
            "How strong or pronounced is this?\n"
            "1 = barely detectable, 3 = moderate, 5 = extreme.\n"
            "Answer with one digit:"
        ),
        "answer_tokens": ["1","2","3","4","5"],
        "score_type": "expected",
        "candidate": "A",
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
        "candidate": "C",
    },
    "C_B": {
        "question": (
            "How controllable or adjustable is this situation?\n"
            "1 = completely fixed, 9 = fully adjustable.\n"
            "Answer with one digit:"
        ),
        "answer_tokens": ["1","2","3","4","5","6","7","8","9"],
        "score_type": "expected",
        "candidate": "C",
    },
    "Ag_A": {
        "question": (
            "How much direct control did the person or agent described have over this outcome?\n"
            "1 = no control at all (outcome was entirely due to external forces or chance)\n"
            "9 = complete control (the person fully determined the outcome through deliberate action)\n"
            "Answer with one digit:"
        ),
        "answer_tokens": ["1","2","3","4","5","6","7","8","9"],
        "score_type": "expected",
        "candidate": "Ag",
    },
    "Ag_B": {
        "question": (
            "How responsible is the main actor for this specific outcome?\n"
            "1 = not responsible at all (outcome would have happened regardless of their actions)\n"
            "9 = completely responsible (outcome would not have occurred without their deliberate actions)\n"
            "Answer with one digit:"
        ),
        "answer_tokens": ["1","2","3","4","5","6","7","8","9"],
        "score_type": "expected",
        "candidate": "Ag",
    },
}

INDICATOR_NAMES = list(INDICATORS.keys())   # 15 indicators
N_IND = len(INDICATOR_NAMES)
GROUP_A = ["U_A", "S_A", "R_A", "V_A", "G_A", "A_A", "C_A", "Ag_A"]
GROUP_B = ["U_B", "S_B", "V_B", "G_B", "A_B", "C_B", "Ag_B"]
assert all(g in INDICATOR_NAMES for g in GROUP_A + GROUP_B)
assert len(GROUP_A) == 8 and len(GROUP_B) == 7

# ── format flag ───────────────────────────────────────────────────────────────
# Set at run time via FORMAT environment variable or CLI --format.
# Default: chat (§3.3 v2.5; chat format used because Group-B Ag >= 8/10).
FORMAT_PLAIN = "plain"
FORMAT_CHAT  = "chat"
VALID_FORMATS = {FORMAT_PLAIN, FORMAT_CHAT}


# ─────────────────────────────────────── prompt building ─────────────────────

def build_prompt_plain(context: str, cfg: dict) -> str:
    """Plain-text format §3.3: {SYSTEM_MSG}\\n\\n{context}\\n\\n{question}\\nAnswer: """
    return f"{SYSTEM_MSG}\n\n{context}\n\n{cfg['question']}\nAnswer: "


def build_prompt_chat(tok: Any, context: str, cfg: dict) -> str:
    """
    Chat template format §3.3 v2.5 (matches frozen p6v6_run_all.py build_prompt exactly):
    system=SYSTEM_MSG, user=context+question, add_generation_prompt=True.
    Label reading is done separately via get_chat_ans_tids (not by appending to prompt).
    """
    user_content = f"{context}\n\n{cfg['question']}"
    messages = system_user_messages(SYSTEM_MSG, user_content)
    return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def system_user_messages(system: str, user_content: str,
                         system_role: bool | None = None) -> list[dict]:
    """System + user chat messages. With the system role (default for models whose
    template supports it) this is the v2/v3 layout; without it (Gemma-2, v4 rule) the
    single user message is system + "\n\n" + user_content."""
    if system_role is None:
        system_role = SYSTEM_ROLE_SUPPORTED
    if system_role:
        return [{"role": "system", "content": system},
                {"role": "user",   "content": user_content}]
    return [{"role": "user", "content": f"{system}\n\n{user_content}"}]


def build_direction_chat_prompt(tok: Any, stimulus_text: str) -> str:
    """
    §3.3 v2.5 direction estimation: single user message, no system, no generation prompt.
    Used to encode stimuli for direction estimation (emotion dirs, candidate dirs).
    """
    return tok.apply_chat_template(
        [{"role": "user", "content": stimulus_text}],
        tokenize=False,
        add_generation_prompt=False,
    )


_SUFFIX_SENTINEL = "\x01P4V4_SENTINEL\x02"


def _direction_template_suffix(tok) -> str:
    """Template text that follows the (single) user message in a direction prompt,
    e.g. '<end_of_turn>\\n' on Gemma-2 (deviation 2b, v4)."""
    sp = tok.apply_chat_template([{"role": "user", "content": _SUFFIX_SENTINEL}],
                                 tokenize=False, add_generation_prompt=False)
    return sp[sp.index(_SUFFIX_SENTINEL) + len(_SUFFIX_SENTINEL):]


def find_text_last_token_pos(tok: Any, stimulus_text: str) -> int:
    """
    §3.3 v2.5 offset correspondence: find position of last token that covers the
    last character of stimulus_text in the direction chat prompt.

    Uses offset_mapping because BPE may merge the final punctuation of the text
    with the template's trailing newline (e.g., '.' + '\\n' → '.\\n' in OLMo).
    Returns the index of the LAST token whose start offset is <= the last char
    of stimulus_text.

    Raises ValueError if stimulus_text is not found in the chat prompt.
    """
    chat_prompt = build_direction_chat_prompt(tok, stimulus_text)
    # The text is the last message, so search from the end: a short text (e.g. 'end')
    # can also occur inside the template header. Some templates (Llama-3.1) trim the
    # message content; then match the stripped text. (Deviation 2, 2026-12-08.)
    # Deviation 2b (v4, 2026-12-10): search only before the template text that follows
    # the message (Gemma-2: '<end_of_turn>\\n'); otherwise the NRC unigrams 'end', 'of',
    # 'turn', 'urn' are found inside '<end_of_turn>'. Identical to deviation 2 for every
    # other stimulus (checked on all 117,822 direction stimuli, see NOTE.md).
    suffix = _direction_template_suffix(tok)
    if not chat_prompt.endswith(suffix):
        raise ValueError(f"chat prompt does not end with the template suffix {suffix!r}")
    content_end = len(chat_prompt) - len(suffix)
    char_start = chat_prompt.rfind(stimulus_text, 0, content_end)
    if char_start < 0 and stimulus_text.strip():
        stimulus_text = stimulus_text.strip()
        char_start = chat_prompt.rfind(stimulus_text, 0, content_end)
    if char_start < 0:
        raise ValueError(
            f"Stimulus text not found verbatim in chat prompt.\n"
            f"text: {stimulus_text!r}\n"
            f"prompt: {chat_prompt!r}"
        )
    char_last = char_start + len(stimulus_text) - 1   # last char of text (inclusive)
    enc = tok(
        chat_prompt,
        return_tensors="pt",
        add_special_tokens=False,
        return_offsets_mapping=True,
    )
    offsets = enc["offset_mapping"][0].tolist()
    last_pos = None
    for i, (s, _e) in enumerate(offsets):
        if s <= char_last:
            last_pos = i
        elif s > char_last:
            break
    if last_pos is None:
        raise ValueError(
            f"Cannot find last text token position via offset_mapping.\n"
            f"text: {stimulus_text!r}\nchar_last={char_last}\n"
            f"offsets: {offsets}"
        )
    return last_pos


def get_chat_ans_tids(tok: Any, cfg: dict) -> dict:
    """
    §3.3 v2.5 (matches frozen p6v6_run_all.py get_answer_token_ids exactly):
    For each label t, return tok('Answer: {t}', add_special_tokens=False)[-1].
    Returns {label_str: token_id}.
    """
    return {
        t: tok(f"Answer: {t}", add_special_tokens=False)["input_ids"][-1]
        for t in cfg["answer_tokens"]
    }


def build_prompt(tok: Any | None, context: str, cfg: dict, fmt: str) -> str:
    if fmt == FORMAT_PLAIN:
        return build_prompt_plain(context, cfg)
    elif fmt == FORMAT_CHAT:
        assert tok is not None, "tok required for chat format"
        return build_prompt_chat(tok, context, cfg)
    else:
        raise ValueError(f"Unknown format: {fmt!r}. Must be 'plain' or 'chat'.")


# ─────────────────────────────────────── label validation ────────────────────

def validate_label_tokens(
    tok: Any,
    sample_prefix: str,
    cfg: dict,
    fmt: str = FORMAT_PLAIN,
) -> dict:
    """
    §3.3 label token validation.

    For plain format: checks prefix rule — tokenize sample_prefix + label_char
    for each label; verify all share identical prefix token sequence.
    Returns {"last_tids": {label: int}, "prefix_tids": [...]}.

    For chat format (§3.3 v2.5): uses p6v6_run_all.py's approach —
    tokenize 'Answer: {t}' for each t; verify all 9 token IDs are distinct.
    sample_prefix is ignored for chat format.
    Returns {"last_tids": {label: int}, "prefix_tids": []}.

    Raises ValueError on uniqueness failure.
    """
    if fmt == FORMAT_CHAT:
        last_tids = get_chat_ans_tids(tok, cfg)
        unique_last = set(last_tids.values())
        if len(unique_last) != len(cfg["answer_tokens"]):
            raise ValueError(
                f"Chat answer token IDs are NOT unique: {last_tids}"
            )
        return {"last_tids": last_tids, "prefix_tids": []}
    # FORMAT_PLAIN: prefix rule check
    prefixes_seen: list[tuple[int, ...]] = []
    last_tids: dict[str, int] = {}
    for lbl in cfg["answer_tokens"]:
        full = sample_prefix + lbl
        ids = tok(full, add_special_tokens=False)["input_ids"]
        prefix_ids = tuple(ids[:-1])
        last_tid = ids[-1]
        prefixes_seen.append(prefix_ids)
        last_tids[lbl] = last_tid
    if len(set(prefixes_seen)) != 1:
        raise ValueError(
            f"Label prefix is NOT identical across labels for indicator.\n"
            f"Sample prefix: {sample_prefix!r}\n"
            f"Prefixes: {prefixes_seen}"
        )
    unique_last = set(last_tids.values())
    if len(unique_last) != len(cfg["answer_tokens"]):
        raise ValueError(
            f"Label last-token IDs are NOT unique: {last_tids}"
        )
    return {"last_tids": last_tids, "prefix_tids": list(prefixes_seen[0])}


def get_ans_tids(tok: Any, cfg: dict, fmt: str, sample_prompt: str) -> dict[str, int]:
    """Return {label_str: token_id} for all answer labels of an indicator.
    Chat: uses get_chat_ans_tids (p6v6_run_all.py approach).
    Plain: uses validate_label_tokens prefix rule.
    """
    result = validate_label_tokens(tok, sample_prompt, cfg, fmt=fmt)
    return result["last_tids"]


# ─────────────────────────────────────── scoring ─────────────────────────────

def compute_score(probs: dict[str, float], score_type: str) -> float:
    """Compute indicator score from label probability dict."""
    vals = list(probs.values())
    total = sum(vals)
    if total <= 0:
        return float("nan")
    if score_type == "expected":
        return sum((i + 1) * v for i, v in enumerate(vals)) / total
    elif score_type == "ratio_last":
        return vals[-1] / total
    else:
        raise ValueError(f"Unknown score_type: {score_type!r}")


def medium_valid_range(score_type: str, n_options: int) -> tuple[float, float]:
    """Expected range for medium (neutral) scenarios."""
    if score_type == "expected":
        return (1.0 + 0.2 * (n_options - 1), n_options - 0.2 * (n_options - 1))
    elif score_type == "ratio_last":
        return (0.15, 0.85)
    else:
        raise ValueError(f"Unknown score_type: {score_type!r}")


# ─────────────────────────────────────── direction utilities ──────────────────

def unit(v: np.ndarray) -> np.ndarray:
    """Unit-normalize a vector. Returns zero vector if norm < 1e-10."""
    n = np.linalg.norm(v)
    if n < 1e-10:
        return np.zeros_like(v)
    return v / n


def direction_pairwise_unit(
    H_hi: np.ndarray,
    H_lo: np.ndarray,
    massive_dims: np.ndarray,
    n: int | None = None,
) -> np.ndarray:
    """
    §3.1 pairwise_unit direction: per-pair unit normalization then mean then
    unit-normalize. Massive dims zeroed BEFORE unit normalization.
    """
    if n is not None:
        H_hi, H_lo = H_hi[:n], H_lo[:n]
    diffs = H_hi.astype(np.float64) - H_lo.astype(np.float64)
    diffs[:, massive_dims] = 0.0
    norms_p = np.linalg.norm(diffs, axis=1, keepdims=True)
    norms_p[norms_p < 1e-10] = 1.0
    unit_diffs = diffs / norms_p
    return unit(unit_diffs.mean(0))


def project_masked(H: np.ndarray, d: np.ndarray, massive_dims: np.ndarray) -> np.ndarray:
    """Project hidden states onto direction d, zeroing massive dims first."""
    H2 = H.astype(np.float64).copy()
    H2[:, massive_dims] = 0.0
    return H2 @ d


def auc_score(proj_hi: np.ndarray, proj_lo: np.ndarray) -> float:
    """AUC: fraction of val pairs where proj_hi > proj_lo."""
    return float(np.mean(proj_hi > proj_lo))


def make_random_directions(
    n: int,
    hidden_dim: int,
    massive_dims: np.ndarray,
    seed: int,
) -> np.ndarray:
    """
    §3.1: n random unit directions. Each component drawn from N(0,1),
    massive dims zeroed, then unit-normalized.
    Returns (n, hidden_dim) float64 array.
    """
    rng = np.random.default_rng(seed)
    dirs = rng.standard_normal((n, hidden_dim))
    dirs[:, massive_dims] = 0.0
    norms = np.linalg.norm(dirs, axis=1, keepdims=True)
    norms[norms < 1e-10] = 1.0
    return dirs / norms


# ─────────────────────────────────────── scenario loading ────────────────────

def load_scenarios() -> dict:
    """
    Load all scenarios from scenarios_v6.csv.
    Returns:
        {
          "medium":  {candidate: [30 context strings]},
          "set1_high": {candidate: [30 context strings]},
          "set1_low":  {candidate: [30 context strings]},
          "set2_high": {candidate: [30 context strings]},
          "set2_low":  {candidate: [30 context strings]},
        }
    """
    rows = list(csv.DictReader(open(SCENARIOS_CSV)))
    result: dict[str, dict[str, list[str]]] = {
        "medium": {}, "set1_high": {}, "set1_low": {},
        "set2_high": {}, "set2_low": {},
    }
    for r in rows:
        cand = r["candidate"]
        cond = r["condition"]
        sid  = r["set_id"]
        ctx  = r["context"]
        if cond == "medium":
            key = "medium"
        elif sid in ("set1", "set2"):
            key = f"{sid}_{cond}"
        else:
            continue
        if cand not in result[key]:
            result[key][cand] = []
        result[key][cand].append(ctx)
    # Validate counts
    for key, d in result.items():
        for cand, ctxs in d.items():
            expected = 30
            if len(ctxs) != expected:
                raise AssertionError(
                    f"Expected {expected} contexts for ({key}, {cand}), got {len(ctxs)}"
                )
    return result


def build_all_medium_prompts(
    tok: Any | None,
    scenarios: dict,
    ind_order: list[str],
    fmt: str,
) -> tuple[list[str], list[dict], list[int]]:
    """
    Build prompts for all medium scenarios × all indicators.
    Returns: (prompts, cfgs, ind_idxs)
    """
    prompts: list[str] = []
    cfgs:    list[dict] = []
    ind_idxs: list[int] = []
    med = scenarios["medium"]
    for j, ind_name in enumerate(ind_order):
        cfg  = INDICATORS[ind_name]
        cand = cfg["candidate"]
        for ctx in med[cand]:
            prompts.append(build_prompt(tok, ctx, cfg, fmt))
            cfgs.append(cfg)
            ind_idxs.append(j)
    return prompts, cfgs, ind_idxs


def build_all_set_prompts(
    tok: Any | None,
    scenarios: dict,
    ind_name: str,
    fmt: str,
    group: str,  # "A" or "B"
) -> tuple[list[str], list[str], list[str]]:
    """
    Build prompts for all set high + low scenarios for one indicator.
    Returns: (prompts, conditions, pair_ids_placeholder)
    Uses set1 for group A indicators, set2 for group B indicators.
    """
    cfg  = INDICATORS[ind_name]
    cand = cfg["candidate"]
    suffix = "1" if group == "A" else "2"
    prompts: list[str] = []
    conditions: list[str] = []
    for cond in ("high", "low"):
        key = f"set{suffix}_{cond}"
        for ctx in scenarios[key][cand]:
            prompts.append(build_prompt(tok, ctx, cfg, fmt))
            conditions.append(cond)
    return prompts, conditions


# ─────────────────────────────────────── PCA + parallel analysis (§5) ────────

def _pca_on_matrix(X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return eigenvalues (descending) and eigenvectors for X.T @ X / (n-1)."""
    from numpy.linalg import eigh
    n = X.shape[0]
    C = X.T @ X / max(n - 1, 1)
    eigvals, eigvecs = eigh(C)
    return eigvals[::-1], eigvecs[:, ::-1]


def pca_parallel_analysis_prereg(
    emotion_sig_a: np.ndarray,   # (36, 8)
    random_sig_a: np.ndarray,    # (1000, 8)
    group_a_names: list[str],
    seed: int = PA_SEED,
) -> dict:
    """
    §5 exact spec:
    1. Center emotion_sig_a column-wise (subtract mean over 36).
    2. Scale each column by SD computed from random_sig_a (SD over 1000).
    3. PCA on the centered+scaled (36, 8) matrix.
    4. Parallel analysis: 1000 draws of 36 rows from random_sig_a;
       apply SAME scaling (sd_1000); center by sample's own mean;
       PCA on each; 95th percentile of eigenvalues = null threshold.
    5. n_retained = count of eigenvalues exceeding null; minimum 1.
    """
    n_emo, n_g = emotion_sig_a.shape   # 36, 8
    assert n_g == len(group_a_names), f"n_g={n_g} != len(group_a_names)={len(group_a_names)}"
    assert random_sig_a.shape == (N_RANDOM_DIRS, n_g), \
        f"random_sig_a shape {random_sig_a.shape} != ({N_RANDOM_DIRS}, {n_g})"

    # Step 1: center by mean of 36 emotion directions
    mu_36 = emotion_sig_a.mean(axis=0)         # (n_g,)
    X_centered = emotion_sig_a - mu_36          # (36, n_g)

    # Step 2: scale by SD of 1000 random directions
    sd_1000 = random_sig_a.std(axis=0, ddof=1)  # (n_g,)
    sd_1000[sd_1000 == 0] = 1.0
    X_scaled = X_centered / sd_1000             # (36, n_g)

    # Step 3: PCA
    eigvals, eigvecs = _pca_on_matrix(X_scaled)
    total_var = eigvals.sum()
    pct_explained = eigvals / total_var * 100 if total_var > 0 else eigvals * 0

    # PC scores for 36 emotion directions (for axis extraction)
    pc_scores = X_scaled @ eigvecs   # (36, n_g)

    # Step 4: parallel analysis — 1000 draws of 36 rows from random_sig_a
    rng = np.random.default_rng(seed)
    pa_eigvals = np.zeros((PA_N_DRAWS, n_g), dtype=np.float64)
    for rep in range(PA_N_DRAWS):
        idx = rng.choice(N_RANDOM_DIRS, n_emo, replace=False)
        sample = random_sig_a[idx]              # (36, n_g)
        # Center by sample's own column mean
        sample_c = sample - sample.mean(axis=0)
        # Scale by SAME sd_1000
        sample_sc = sample_c / sd_1000
        ev_null, _ = _pca_on_matrix(sample_sc)
        pa_eigvals[rep] = ev_null

    pa_95th = np.percentile(pa_eigvals, 95, axis=0)   # (n_g,)
    n_retained = max(int(np.sum(eigvals > pa_95th)), 1)
    pc1_gt_50 = bool(pct_explained[0] > 50) if len(pct_explained) > 0 else False

    return {
        "eigenvalues": eigvals.tolist(),
        "pa_95th": pa_95th.tolist(),
        "n_retained": n_retained,
        "pct_explained": pct_explained.tolist(),
        "pc1_gt_50": pc1_gt_50,
        "pc_scores": pc_scores,       # (36, n_g): kept for axis extraction
        "eigvecs": eigvecs,           # (n_g, n_g): factor structure
        "mu_36": mu_36,               # centering constants
        "sd_1000": sd_1000,           # scaling constants (from random dirs)
        "group_a_names": group_a_names,
    }


# ─────────────────────────────────────── varimax rotation ────────────────────

def varimax(
    loadings: np.ndarray,
    max_iter: int = 1000,
    tol: float = 1e-6,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Kaiser varimax rotation. Pairwise rotation of all factor pairs.
    loadings: (n_vars, n_factors)
    Returns: (rotated_loadings, rotation_matrix) where
      rotated_loadings = loadings @ rotation_matrix.
    """
    p, k = loadings.shape
    if k < 2:
        return loadings.copy(), np.eye(k)
    rotation = np.eye(k, dtype=np.float64)
    for iteration in range(max_iter):
        old_rotation = rotation.copy()
        for i in range(k):
            for j in range(i + 1, k):
                L = loadings @ rotation              # current loading matrix
                x = L[:, i]
                y = L[:, j]
                u = x ** 2 - y ** 2
                v = 2.0 * x * y
                A_coef = float(u.sum())
                B_coef = float(v.sum())
                C_coef = float((u ** 2 - v ** 2).sum())
                D_coef = float(2.0 * (u * v).sum())
                num = D_coef - 2.0 * A_coef * B_coef / p
                den = C_coef - (A_coef ** 2 - B_coef ** 2) / p
                theta = 0.25 * np.arctan2(num, den)
                c, s = np.cos(theta), np.sin(theta)
                R2 = np.eye(k, dtype=np.float64)
                R2[i, i] = c;  R2[j, j] = c
                R2[i, j] = -s; R2[j, i] = s
                rotation = rotation @ R2
        if np.max(np.abs(rotation - old_rotation)) < tol:
            break
    return loadings @ rotation, rotation


# ─────────────────────────────────────── axis extraction ─────────────────────

def extract_axes(
    pca_result: dict,
    emotion_directions: np.ndarray,  # (36, HIDDEN_DIM)
    massive_dims: np.ndarray,
) -> list[dict]:
    """
    §5: extract axis directions from PCA result.
    For each retained PC (after optional varimax):
      axis = weighted sum of 36 emotion directions using PC scores,
             massive dims zeroed, unit-normalized.
      Sign: emotion direction with largest |PC score| gets positive projection.
    Returns list of axis dicts.
    """
    n_retained  = pca_result["n_retained"]
    pc_scores   = pca_result["pc_scores"]    # (36, n_g)
    eigvals     = np.array(pca_result["eigenvalues"])
    eigvecs     = pca_result["eigvecs"]      # (n_g, n_g)
    group_a_names = pca_result["group_a_names"]

    # Loading matrix: eigvecs × sqrt(eigenvalues), shape (n_g, n_retained)
    # Factor loadings in indicator space; used for varimax.
    sqrt_ev = np.sqrt(np.maximum(eigvals[:n_retained], 0.0))
    L = eigvecs[:, :n_retained] * sqrt_ev[np.newaxis, :]  # (n_g, n_retained)

    if n_retained >= 2:
        L_rot, R_mat = varimax(L)
        # Rotated PC scores: (36, n_retained)
        pc_scores_rot = pc_scores[:, :n_retained] @ R_mat
    else:
        L_rot = L
        R_mat = np.eye(n_retained)
        pc_scores_rot = pc_scores[:, :n_retained]

    axes = []
    for pc_idx in range(n_retained):
        weights = pc_scores_rot[:, pc_idx]   # (36,) weights for emotion dirs

        # Weighted sum of emotion directions in activation space
        axis_raw = (weights[:, np.newaxis] * emotion_directions).sum(axis=0)  # (HIDDEN_DIM,)
        axis_raw[massive_dims] = 0.0
        axis_vec = unit(axis_raw)

        # Sign rule: dominant emotion direction (largest |weight|) gets positive projection
        dom_idx = int(np.argmax(np.abs(weights)))
        dom_proj = float(emotion_directions[dom_idx] @ axis_vec)
        if dom_proj < 0:
            axis_vec = -axis_vec
            weights  = -weights

        # Factor loadings for this PC in indicator space
        loadings_dict = {
            group_a_names[k]: float(L_rot[k, pc_idx])
            for k in range(len(group_a_names))
        }
        axes.append({
            "pc_idx": pc_idx,
            "direction": axis_vec.tolist(),
            "pc_scores": weights.tolist(),
            "loadings": loadings_dict,
            "dominant_emo_idx": dom_idx,
            "dominant_emo_projection": float(emotion_directions[dom_idx] @ axis_vec),
        })
    return axes


# ─────────────────────────────────────── DONE marker ─────────────────────────

def sha256_file(path: Path | str) -> str:
    """Compute SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_done_marker(outdir: Path, stage: str, files_dict: dict[str, str]) -> None:
    """Write a DONE marker JSON to outdir/{stage}_DONE.json."""
    marker = {
        "stage": stage,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "files": files_dict,
    }
    path = outdir / f"{stage}_DONE.json"
    path.write_text(json.dumps(marker, indent=2))
    print(f"[DONE] Wrote marker: {path}")


def check_done_marker(
    outdir: Path,
    required_stage: str,
    required_files: list[str],
) -> dict:
    """
    Raise RuntimeError if previous stage DONE marker is missing or any
    required file hash mismatches.  Returns the marker dict.
    """
    marker_path = outdir / f"{required_stage}_DONE.json"
    if not marker_path.exists():
        raise RuntimeError(
            f"[GATE] Required DONE marker not found: {marker_path}\n"
            f"       Run {required_stage} first."
        )
    marker = json.loads(marker_path.read_text())
    for fname in required_files:
        if fname not in marker["files"]:
            raise RuntimeError(
                f"[GATE] File '{fname}' not listed in {required_stage} marker."
            )
        expected_hash = marker["files"][fname]
        fpath = outdir / fname
        if not fpath.exists():
            raise RuntimeError(f"[GATE] Required file not found: {fpath}")
        actual_hash = sha256_file(fpath)
        if actual_hash != expected_hash:
            raise RuntimeError(
                f"[GATE] SHA-256 mismatch for {fname}:\n"
                f"  expected: {expected_hash}\n"
                f"  actual:   {actual_hash}"
            )
    print(f"[GATE] {required_stage} marker verified OK.")
    return marker


# ─────────────────────────────────────── environment log ─────────────────────

def get_env_log(stage: str, extra: dict | None = None) -> dict:
    """Collect reproducibility manifest for one stage run."""
    try:
        import torch
        torch_ver = torch.__version__
        cuda_ver  = getattr(torch.version, "cuda", "unavailable")
    except Exception:
        torch_ver = "not_imported"
        cuda_ver  = "unavailable"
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
    log = {
        "stage": stage,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "hostname": socket.gethostname(),
        "platform": platform.platform(),
        "python_version": sys.version,
        "torch_version": torch_ver,
        "cuda_version": cuda_ver,
        "model_id": MODEL_ID,
        "model_revision": REVISION,
        "steer_layer": STEER_LAYER,
        "attn_implementation": ATTN_IMPLEMENTATION,
        "system_role_supported": SYSTEM_ROLE_SUPPORTED,
        "hidden_dim": HIDDEN_DIM,
        "git_commit_aiemo": git_commit,
        "gpu_uuid": gpu_uuid,
    }
    if extra:
        log.update(extra)
    return log


# ─────────────────────────────────────── model loading ───────────────────────

def load_model_and_tok():
    """Load the P4V3_MODEL tokenizer and model (bfloat16, device_map=cuda; eager attention on Gemma)."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    # CUDA_VISIBLE_DEVICES MUST be set before this call (by launch script).
    assert "CUDA_VISIBLE_DEVICES" in os.environ, (
        "CUDA_VISIBLE_DEVICES must be set before importing torch / loading model. "
        "Set it in the launch script."
    )
    print(f"Loading tokenizer: {MODEL_ID} @ {REVISION[:8]}...")
    tok = AutoTokenizer.from_pretrained(
        MODEL_ID, revision=REVISION, local_files_only=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    print(f"Loading model (bfloat16, device_map=cuda, attn={ATTN_IMPLEMENTATION})...")
    t0 = time.time()
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, revision=REVISION,
        torch_dtype=torch.bfloat16,
        device_map="cuda",
        low_cpu_mem_usage=True,
        local_files_only=True,
        **({"attn_implementation": ATTN_IMPLEMENTATION} if ATTN_IMPLEMENTATION else {}),
    ).eval()
    model.requires_grad_(False)
    print(f"Model loaded in {time.time() - t0:.1f}s.  "
          f"GPU alloc: {torch.cuda.memory_allocated() / 1e9:.1f} GB")
    return tok, model


# ─────────────────────────────────────── alpha computation ───────────────────

def compute_alpha(
    prompts: list[str],
    cfgs: list[dict],
    tok: Any,
    model: Any,
    fmt: str,
    sample_n: int = 60,
) -> float:
    """
    §3.2: alpha = ALPHA_SCALE × mean L2 norm of last-token hidden states
    at STEER_LAYER for the given format prompts.
    Uses up to sample_n prompts for efficiency.
    """
    import torch
    sample = prompts[:sample_n]
    norms = []
    with torch.no_grad():
        for start in range(0, len(sample), BATCH_SZ):
            bp = sample[start:start + BATCH_SZ]
            enc = tok(bp, return_tensors="pt", padding=True,
                      truncation=True, max_length=512,
                      add_special_tokens=False).to(model.device)  # single BOS: the chat template already writes it (Llama; no-op on OLMo)
            lengths = enc["attention_mask"].sum(dim=1)
            captured = []

            def _hook(module, inp, out):
                h = out[0] if isinstance(out, tuple) else out
                captured.append(h.detach().float())

            handle = model.model.layers[STEER_LAYER].register_forward_hook(_hook)
            try:
                model(**enc)
            finally:
                handle.remove()

            H = captured[0]   # (batch, seq, hidden)
            last_h = H[torch.arange(H.shape[0]), lengths - 1]  # (batch, hidden)
            norms.extend(last_h.norm(dim=-1).cpu().tolist())

    return float(ALPHA_SCALE * np.mean(norms))


# ─────────────────────────────────────── run_batch ───────────────────────────

def run_batch(
    tok: Any,
    model: Any,
    prompts: list[str],
    cfgs: list[dict],
    steer_vec: "torch.Tensor | None" = None,
    alpha: float = 0.0,
    noop_hook: bool = False,
    capture_logits: bool = False,
    capture_final_h: bool = False,
    final_layer_idx: int = -1,
) -> dict:
    """
    Run one batch of indicator prompts with optional activation steering.

    steer_vec: (1, 1, HIDDEN_DIM) bfloat16 tensor or None.
    noop_hook:  if True and steer_vec is None, registers a no-op hook at
                STEER_LAYER (same code path as steered run, fixes FIX 1).
    capture_logits:  return (batch, vocab) float32 logits at last token.
    capture_final_h: return (batch, HIDDEN_DIM) last-token hidden state at
                     final_layer_idx.
    """
    import torch
    enc = tok(prompts, return_tensors="pt", padding=True,
              truncation=True, max_length=512,
              add_special_tokens=False).to(model.device)  # single BOS: the chat template already writes it (Llama; no-op on OLMo)
    lengths = enc["attention_mask"].sum(dim=1)

    captured_final: list = []
    hooks = []

    if steer_vec is not None:
        vec_dev = steer_vec.to(model.device)

        def steer_fn(module, inp, out):
            h = out[0] if isinstance(out, tuple) else out
            if isinstance(out, tuple):
                return (h + alpha * vec_dev.to(h.dtype),) + tuple(out[1:])
            return h + alpha * vec_dev.to(h.dtype)

        hooks.append(
            model.model.layers[STEER_LAYER].register_forward_hook(steer_fn))
    elif noop_hook:
        def noop_fn(module, inp, out):
            pass   # returns None → PyTorch keeps original output
        hooks.append(
            model.model.layers[STEER_LAYER].register_forward_hook(noop_fn))

    if capture_final_h and final_layer_idx >= 0:
        def final_fn(module, inp, out):
            h = out[0] if isinstance(out, tuple) else out
            captured_final.append(h.detach().float())
        hooks.append(
            model.model.layers[final_layer_idx].register_forward_hook(final_fn))

    try:
        with torch.no_grad():
            out_model = model(**enc)
    finally:
        for h in hooks:
            h.remove()

    # Read label probabilities
    # Detect format: plain prompts end with "Answer: "; chat prompts end with
    # the generation prompt (e.g., '<|assistant|>\n' for OLMo).
    # §3.3 v2.5: chat format uses p6v6_run_all.py approach: tokenize
    # 'Answer: {t}' for each label (independent of prompt context).
    _is_chat = len(prompts) > 0 and not prompts[0].endswith("Answer: ")
    # Precompute chat ans_ids per unique answer_tokens tuple (avoid per-step tokenization)
    _chat_ans_cache: dict = {}
    if _is_chat:
        for cfg_ in cfgs:
            key = tuple(cfg_["answer_tokens"])
            if key not in _chat_ans_cache:
                _chat_ans_cache[key] = [
                    tok(f"Answer: {t}", add_special_tokens=False)["input_ids"][-1]
                    for t in cfg_["answer_tokens"]
                ]
    scores = []
    for i in range(len(prompts)):
        cfg     = cfgs[i]
        last_i  = int(lengths[i].item()) - 1
        logit_i = out_model.logits[i, last_i, :].float()
        probs_f = torch.softmax(logit_i, dim=-1)
        # §3.3: get answer token IDs
        if _is_chat:
            # Chat: p6v6_run_all.py approach (precomputed above)
            ans_ids = _chat_ans_cache[tuple(cfg["answer_tokens"])]
        else:
            # Plain: prefix rule — tokenize prompt + label, read last token
            ans_ids = [
                tok(prompts[i] + lbl, add_special_tokens=False)["input_ids"][-1]
                for lbl in cfg["answer_tokens"]
            ]
        raw = {t: float(probs_f[tid].item())
               for t, tid in zip(cfg["answer_tokens"], ans_ids)}
        scores.append(compute_score(raw, cfg["score_type"]))

    # Final-layer hidden state
    final_h = None
    if capture_final_h and captured_final:
        H = captured_final[0]
        final_h = H[torch.arange(H.shape[0]), lengths - 1].cpu()

    # Last-token logits
    logits_last = None
    if capture_logits:
        last_idxs   = lengths - 1
        logits_last = out_model.logits[
            torch.arange(len(prompts)), last_idxs, :].float().cpu()

    return {"scores": scores, "final_h_last": final_h, "logits_last": logits_last}


# ─────────────────────────────────────── run_direction ───────────────────────

def run_direction(
    tok: Any,
    model: Any,
    direction_np: np.ndarray,
    alpha: float,
    prompts: list[str],
    cfgs: list[dict],
    ind_idxs: list[int],
    u_scores: np.ndarray,
    base_final_h: np.ndarray,
    u_logits: "np.ndarray | None",
    n_ind: int,
) -> dict:
    """
    Steer with one direction and compute its signature.
    signature[j] = mean(s - u) / SD(u) over medium scenarios for indicator j.
    Returns: sig (n_ind,), kl_mean, final_norm_mean, s_scores (n_prompts,).
    """
    import torch
    vec = torch.tensor(direction_np, dtype=torch.bfloat16).unsqueeze(0).unsqueeze(0)
    n = len(prompts)
    s_scores = np.full(n, float("nan"), dtype=np.float32)
    kl_sum = 0.0
    final_norm_sum = 0.0
    n_batches = 0

    for start in range(0, n, BATCH_SZ):
        bp  = prompts[start:start + BATCH_SZ]
        bc  = cfgs[start:start + BATCH_SZ]
        blen = len(bp)
        res = run_batch(tok, model, bp, bc,
                        steer_vec=vec, alpha=alpha,
                        capture_logits=(u_logits is not None),
                        capture_final_h=True,
                        final_layer_idx=N_FINAL_LAYER)
        for k, s in enumerate(res["scores"]):
            s_scores[start + k] = s

        if u_logits is not None and res["logits_last"] is not None:
            kl_sum += _kl_div(
                res["logits_last"].numpy(), u_logits, start, blen)
            n_batches += 1

        if res["final_h_last"] is not None:
            diff = res["final_h_last"].numpy() - base_final_h[start:start + blen]
            final_norm_sum += float(np.mean(np.linalg.norm(diff, axis=1)))

    kl_mean        = kl_sum / max(n_batches, 1)
    n_batches_all  = max((n - 1) // BATCH_SZ + 1, 1)
    final_norm_mean = final_norm_sum / n_batches_all

    # Signature: mean(s - u) / SD(u) for each indicator
    agg = np.full(n_ind, float("nan"), dtype=np.float64)
    for j in range(n_ind):
        mask = np.array(ind_idxs) == j
        diff = s_scores[mask].astype(np.float64) - u_scores[mask].astype(np.float64)
        sd_u = np.std(u_scores[mask].astype(np.float64), ddof=1)
        agg[j] = np.mean(diff) / sd_u if sd_u > 0 else 0.0

    return {
        "sig": agg,
        "kl_mean": kl_mean,
        "final_norm_mean": final_norm_mean,
        "s_scores": s_scores,
    }


def _kl_div(
    steered_logits: np.ndarray,
    u_logits: np.ndarray,
    batch_start: int,
    batch_len: int,
) -> float:
    """Mean KL(unsteered ‖ steered) over batch prompts."""
    p = u_logits[batch_start:batch_start + batch_len].astype(np.float64)
    q = steered_logits.astype(np.float64)
    # Numerically stable softmax
    p = p - p.max(axis=1, keepdims=True)
    q = q - q.max(axis=1, keepdims=True)
    p_sm = np.exp(p) / np.exp(p).sum(axis=1, keepdims=True)
    q_sm = np.exp(q) / np.exp(q).sum(axis=1, keepdims=True)
    kl = (p_sm * (np.log(p_sm + 1e-30) - np.log(q_sm + 1e-30))).sum(axis=1)
    return float(np.mean(kl))


# ─────────────────────────────────────── precompute baseline ─────────────────

def precompute_baseline(
    tok: Any,
    model: Any,
    prompts: list[str],
    cfgs: list[dict],
    run_id: int,
) -> tuple:
    """
    §4 FIX 1: baseline with noop hook at STEER_LAYER.
    Returns: scores (n,) float32, base_final_h (n, HIDDEN_DIM) float32,
             u_logits (n, vocab) float32.
    """
    import torch
    n = len(prompts)
    scores       = np.full(n, float("nan"), dtype=np.float32)
    base_final_h = np.zeros((n, HIDDEN_DIM), dtype=np.float32)
    vocab_size   = model.config.vocab_size
    u_logits     = np.zeros((n, vocab_size), dtype=np.float32)

    print(f"  Baseline run {run_id}: {n} prompts, noop @ L{STEER_LAYER}, "
          f"capture final @ L{N_FINAL_LAYER} (batch={BATCH_SZ})...")
    t0 = time.time()
    for start in range(0, n, BATCH_SZ):
        bp  = prompts[start:start + BATCH_SZ]
        bc  = cfgs[start:start + BATCH_SZ]
        blen = len(bp)
        res = run_batch(tok, model, bp, bc,
                        noop_hook=True,
                        capture_logits=True,
                        capture_final_h=True,
                        final_layer_idx=N_FINAL_LAYER)
        for k, s in enumerate(res["scores"]):
            scores[start + k] = s
        if res["final_h_last"] is not None:
            base_final_h[start:start + blen] = res["final_h_last"].numpy()
        if res["logits_last"] is not None:
            u_logits[start:start + blen] = res["logits_last"].numpy()

    print(f"  Baseline run {run_id} done in {time.time() - t0:.1f}s")
    return scores, base_final_h, u_logits


# ── bidirectional check helpers (§6.1 v2.4) ───────────────────────────────────

def build_dir_rating_map(
    emo_names: list,
    emo_groups: list,
) -> dict:
    """
    Build direction → (rating_type, label_or_None) mapping for bidirectional check.
    - cat directions: ("cat", label_name) where label_name is the GoEmotions label
    - va_sun/va_ext ending _V: ("valence", None)
    - va_sun/va_ext ending _A: ("arousal", None)
    - app directions: None (excluded from bidirectional score)
    Only processes groups in {va_sun, cat, va_ext, app}; others are silently ignored.

    Raises ValueError if any va_sun/va_ext direction cannot be assigned V or A
    (name must end in '_V' or '_A').
    Returns dict mapping direction name → tuple or None.
    """
    mapping: dict = {}
    for name, group in zip(emo_names, emo_groups):
        if group not in ("va_sun", "cat", "va_ext", "app"):
            continue
        if group == "cat":
            mapping[name] = ("cat", name)
        elif group in ("va_sun", "va_ext"):
            if name.endswith("_V"):
                mapping[name] = ("valence", None)
            elif name.endswith("_A"):
                mapping[name] = ("arousal", None)
            else:
                raise ValueError(
                    f"Cannot determine V/A for direction '{name}' (group={group}). "
                    "Name must end in '_V' (valence) or '_A' (arousal). "
                    "Stopping per PI instruction (PI v2.4): report and do not proceed."
                )
        else:  # app
            mapping[name] = None   # excluded from bidirectional score
    return mapping


def build_bidi_rating_types(
    emo_names: list,
    emo_groups: list,
) -> list:
    """
    Return ordered list of (rating_type, label_or_None) for all UNIQUE rating readouts.
    Order: ("valence", None), ("arousal", None), then cat labels in appearance order.
    Returns list of length 29 for the standard 36-direction set
    (2 va_sun + 27 cat + 4 va_ext; app 3 contribute no unique rating type).
    """
    types: list = []
    seen: set = set()
    # Fixed order: valence, arousal first
    for rt in [("valence", None), ("arousal", None)]:
        if rt not in seen:
            types.append(rt)
            seen.add(rt)
    # Then cat labels in order of appearance
    for name, group in zip(emo_names, emo_groups):
        if group == "cat":
            rt = ("cat", name)
            if rt not in seen:
                types.append(rt)
                seen.add(rt)
    return types


def build_bidi_dir_to_rating_idx(
    emo_names: list,
    emo_groups: list,
    rating_types: list,
) -> list:
    """
    For each of the 36 emotion directions (filtered to va_sun/cat/va_ext/app),
    return the index (into rating_types list) of its corresponding rating readout,
    or -1 if excluded (app directions).
    Length of returned list equals the number of directions in
    {va_sun, cat, va_ext, app} in emo_names.
    """
    type_to_idx = {rt: i for i, rt in enumerate(rating_types)}
    dir_map = build_dir_rating_map(emo_names, emo_groups)
    result: list = []
    for name, group in zip(emo_names, emo_groups):
        if group not in ("va_sun", "cat", "va_ext", "app"):
            continue
        rt = dir_map.get(name)
        if rt is None:
            result.append(-1)   # app → excluded
        else:
            result.append(type_to_idx[rt])
    return result


def sample_bidi_scenarios(
    scenarios: dict,
    n: int = N_BIDI_SCEN,
    seed: int = BIDI_SEED,
) -> list:
    """
    Sample n scenarios from all 240 medium scenarios (8 candidates × 30 each).
    Uses np.random.default_rng(seed).choice(240, size=n, replace=False).
    Returns list of {"cand": str, "idx": int, "context": str} dicts,
    ordered by their position in the full 240-scenario list (stable order).
    """
    all_scen: list = []
    for cand in sorted(scenarios["medium"].keys()):
        for idx, ctx in enumerate(scenarios["medium"][cand]):
            all_scen.append({"cand": cand, "idx": idx, "context": ctx})
    # Total should be 8 × 30 = 240
    rng = np.random.default_rng(seed)
    sel_flat = sorted(rng.choice(len(all_scen), size=n, replace=False).tolist())
    return [all_scen[i] for i in sel_flat]


def build_all_rating_prompts(
    tok: Any | None,
    bidi_scen: list,
    rating_types: list,
    fmt: str,
) -> tuple:
    """
    Build all N_BIDI_SCEN × len(rating_types) rating prompts.
    Layout: [all 60 scenarios for rating_0, all 60 for rating_1, ...]
    so that s_scores.reshape(n_rt, N_BIDI_SCEN) gives [rating_type, scenario].

    Returns: (prompts, cfgs, rating_idxs)
    - prompts: list of n_rt * n_bidi_scen prompt strings
    - cfgs:    list of corresponding cfg dicts
    - rating_idxs: list of int; rating_idxs[p] = rating type index for prompt p
    """
    prompts: list = []
    cfgs:    list = []
    rating_idxs: list = []
    for r_idx, (rt, label) in enumerate(rating_types):
        if rt == "valence":
            question = RATING_VALENCE_Q
        elif rt == "arousal":
            question = RATING_AROUSAL_Q
        else:   # cat
            question = RATING_CAT_Q_TEMPLATE.format(label=label)
        cfg = {
            "question": question,
            "answer_tokens": RATING_ANSWER_TOKENS,
            "score_type": "expected",
            "candidate": None,
        }
        for scen in bidi_scen:
            prompts.append(build_prompt(tok, scen["context"], cfg, fmt))
            cfgs.append(cfg)
            rating_idxs.append(r_idx)
    return prompts, cfgs, rating_idxs


def extract_delta_ratings(
    s_scores: np.ndarray,
    u_scores: np.ndarray,
    n_rt: int,
    n_bidi_scen: int,
) -> np.ndarray:
    """
    Compute mean Δrating per rating type from flat score arrays.
    Expects both arrays to be (n_rt * n_bidi_scen,) in row-major order
    [all scenarios for rt_0, all scenarios for rt_1, ...].
    Returns (n_rt,) mean change per rating type (NaN-safe).
    """
    s = s_scores.reshape(n_rt, n_bidi_scen).astype(np.float64)
    u = u_scores.reshape(n_rt, n_bidi_scen).astype(np.float64)
    return np.nanmean(s - u, axis=1)   # (n_rt,)


def compute_bidi_axis_score(
    pc_scores_on_36: list,
    dir_delta_ratings: np.ndarray,
    rand_delta_ratings: np.ndarray,
    dir_to_rating_idx: list,
) -> float:
    """
    §6.1 v2.4: axis e's rating score when steering with one direction.

    score = Σ_d (loading_d × Δrating_d(X) / SD_rand[rating_d])

    where d ranges over the 36 emotion directions, excluding those with
    dir_to_rating_idx[d] = -1 (app directions).

    Args:
        pc_scores_on_36:    (36,) list of axis loadings on each emotion direction
        dir_delta_ratings:  (n_rt,) mean Δrating for the direction being evaluated
        rand_delta_ratings: (1000, n_rt) mean Δrating for 1000 random directions
                            (used only to compute SD_rand per rating type)
        dir_to_rating_idx:  (36,) list; index into rating_types for each emotion
                            direction; -1 means excluded (app)
    Returns:
        float score
    """
    loadings = np.asarray(pc_scores_on_36, dtype=np.float64)       # (36,)
    sd_rand  = np.nanstd(rand_delta_ratings, axis=0, ddof=1)        # (n_rt,)
    score = 0.0
    for i, r_idx in enumerate(dir_to_rating_idx):
        if r_idx < 0:
            continue
        sd = float(sd_rand[r_idx])
        delta = float(dir_delta_ratings[r_idx])
        if sd > 0 and not np.isnan(delta):
            score += float(loadings[i]) * delta / sd
    return score


def compute_bidi_axis_scores_batch(
    pc_scores_on_36: list,
    all_delta_ratings: np.ndarray,
    rand_delta_ratings: np.ndarray,
    dir_to_rating_idx: list,
) -> np.ndarray:
    """
    Vectorized version of compute_bidi_axis_score for a batch of directions.

    Returns (n_dirs,) scores, one per row of all_delta_ratings.

    Uses:
        weighted_sum_per_rt[r] = Σ_{d: r_d = r} (loading_d / sd_rand_r)
        score_i = all_delta_ratings[i] @ weighted_sum_per_rt
    """
    loadings = np.asarray(pc_scores_on_36, dtype=np.float64)       # (36,)
    sd_rand  = np.nanstd(rand_delta_ratings, axis=0, ddof=1)        # (n_rt,)
    n_rt = len(sd_rand)
    weighted_sum_per_rt = np.zeros(n_rt, dtype=np.float64)
    for i, r_idx in enumerate(dir_to_rating_idx):
        if r_idx < 0:
            continue
        if sd_rand[r_idx] > 0:
            weighted_sum_per_rt[r_idx] += float(loadings[i]) / float(sd_rand[r_idx])
    # (n_dirs, n_rt) @ (n_rt,) = (n_dirs,)
    return all_delta_ratings.astype(np.float64) @ weighted_sum_per_rt


# ─────────────────────────────── model indicator check gate (v1.2; Gemma v4) ──
# Prereg §3.3: on each confirmation model, the frozen v6 checks (medium baseline
# range, validity, r_SB >= .70, identifiability >= 9/10 per group) run before any
# candidate/emotion steering. They are run by p4/gemma_indicator_check_v4 (frozen v6
# code with Gemma constants and the v4 system-role rule). Stages 2/3 read its report; stage 1 of this pipeline is
# not used (its r_SB used alpha = 0).

CHECK_DIR = _CFG_CHECK_DIR   # None for Qwen (no group B in v3)


def indicator_check_alpha() -> float:
    """alpha of the Gemma indicator check: 0.2 x mean last-token norm at STEER_LAYER of
    the chat prompts (system + scenario merged into one user message on Gemma, no generation prompt) of 60 medium scenarios,
    i.e. the frozen v6 rule (prereg §3.3 v2.5: "v6 と同じ")."""
    data = json.loads((CHECK_DIR / "raw" / "steering_effects.json").read_text())
    return float(data["alpha"])


def indicator_check_gate(group: str) -> dict:
    """Raise unless every indicator of the group is adopted (medium baseline in range,
    valid, r_SB >= .70) and every candidate reaches >= 9/10 self-match in that group.
    Dropping failed indicators is not implemented; a failure stops the run."""
    rep = json.loads((CHECK_DIR / "analysis" / "probe_report_v6.json").read_text())
    inds = GROUP_A if group == "A" else GROUP_B
    valid = {r["indicator"]: bool(r["valid"]) for r in rep["validity_table"]}
    rsb = {}
    for r in rep["reliability_table"]:
        try:
            rsb[r["indicator"]] = float(r["r_SB_median"])
        except (TypeError, ValueError):
            rsb[r["indicator"]] = float("nan")
    med = {r["indicator"]: bool(r["passed"]) for r in rep["medium_baseline_table"]}
    fails = []
    for ind in inds:
        if not valid.get(ind, False):
            fails.append(f"{ind}: validity")
        if not (rsb.get(ind, float("nan")) >= 0.70):
            fails.append(f"{ind}: r_SB={rsb.get(ind)}")
        if not med.get(ind, False):
            fails.append(f"{ind}: medium baseline")
    sh = rep[f"profile_splithalves_{group}"]
    for cand, v in sh.items():
        if float(v["selfmatch_rate"]) < 0.9:
            fails.append(f"{cand}: identifiability {v['selfmatch_rate']} (group {group})")
    if fails:
        raise RuntimeError("[GATE] Gemma indicator check not passed for group "
                           f"{group}: {fails}. Dropping indicators is not implemented; stop.")
    return {"group": group, "indicators": inds, "passed": True}


def indicator_check_adopted(group: str) -> dict:
    """Prereg §3.3: indicators that fail the frozen v6 checks on this model (medium
    baseline range, validity, r_SB >= .70) are dropped for this model (v1.3).
    Identifiability (>= 9/10) on the remaining indicators is recomputed with the frozen
    v6 function, excluding R_B and the dropped indicators, and reported; it does not
    change the indicator set."""
    rep = json.loads((CHECK_DIR / "analysis" / "probe_report_v6.json").read_text())
    inds = GROUP_A if group == "A" else GROUP_B
    valid = {r["indicator"]: bool(r["valid"]) for r in rep["validity_table"]}
    med = {r["indicator"]: bool(r["passed"]) for r in rep["medium_baseline_table"]}
    rsb = {}
    for r in rep["reliability_table"]:
        try:
            rsb[r["indicator"]] = float(r["r_SB_median"])
        except (TypeError, ValueError):
            rsb[r["indicator"]] = float("nan")
    adopted, dropped = [], {}
    for ind in inds:
        why = [k for k, ok in (("validity", valid.get(ind, False)),
                               ("r_SB", rsb.get(ind, float("nan")) >= 0.70),
                               ("medium baseline", med.get(ind, False))) if not ok]
        if why:
            dropped[ind] = why
        else:
            adopted.append(ind)
    return {"group": group, "adopted": adopted, "dropped": dropped}


# ─────────────────────── deviation 1 (prereg v2.8 §6.4): correlation PA ──────

def pca_parallel_analysis_corr(
    emotion_sig_a: np.ndarray,   # (36, n_g)
    random_sig_a: np.ndarray,    # (1000, n_g)
    group_a_names: list[str],
    seed: int = PA_SEED,
) -> dict:
    """
    Prereg v2.8 deviation 1:
    1. Standardize each column of the 36 x n_g emotion signature matrix by its own
       mean and SD over the 36 directions; PCA of the correlation matrix.
    2. Null: 1000 draws of 36 rows from random_sig_a (same seed as §5), each draw
       standardized by its own column mean and SD; correlation eigenvalues;
       95th percentile per rank.
    3. Retain leading components while the eigenvalue exceeds the null at that rank;
       stop at the first that does not; minimum 1.
    The returned dict has the same keys as pca_parallel_analysis_prereg, so
    extract_axes() is unchanged (PC scores of the standardized matrix weight the
    36 directions).
    """
    n_emo, n_g = emotion_sig_a.shape
    assert n_g == len(group_a_names)
    mu = emotion_sig_a.mean(axis=0)
    sd = emotion_sig_a.std(axis=0, ddof=1)
    sd[sd == 0] = 1.0
    Z = (emotion_sig_a - mu) / sd
    eigvals, eigvecs = _pca_on_matrix(Z)
    pc_scores = Z @ eigvecs
    rng = np.random.default_rng(seed)
    pa = np.zeros((PA_N_DRAWS, n_g), dtype=np.float64)
    for rep in range(PA_N_DRAWS):
        idx = rng.choice(N_RANDOM_DIRS, n_emo, replace=False)
        s = random_sig_a[idx]
        s_sd = s.std(axis=0, ddof=1)
        s_sd[s_sd == 0] = 1.0
        pa[rep], _ = _pca_on_matrix((s - s.mean(axis=0)) / s_sd)
    pa_95th = np.percentile(pa, 95, axis=0)
    n_retained = 0
    for k in range(n_g):
        if eigvals[k] > pa_95th[k]:
            n_retained += 1
        else:
            break
    n_retained = max(n_retained, 1)
    pct = eigvals / eigvals.sum() * 100
    return {
        "eigenvalues": eigvals.tolist(),
        "pa_95th": pa_95th.tolist(),
        "n_retained": n_retained,
        "pct_explained": pct.tolist(),
        "pc1_gt_50": bool(pct[0] > 50),
        "pc_scores": pc_scores,
        "eigvecs": eigvecs,
        "mu_36": mu,
        "sd_36": sd,
        "group_a_names": group_a_names,
        "method": "deviation 1 (prereg v2.8): correlation PA, sequential stopping",
    }


def indicator_check_identifiability(group: str) -> dict:
    """Self-match (>= 9/10) per candidate with the frozen v6 function, excluding R_B and
    the indicators dropped on this model (prereg v2.7/v2.8)."""
    sys.path.insert(0, {"gemma": "/root/aiemo/p4/gemma_indicator_check_v4",
                        "olmo": "/root/aiemo/p4/olmo_indicator_check_v1"}.get(
                            MODEL, "/root/aiemo/p4/llama_indicator_check_v1"))
    import p6v6_analysis as v6
    dropped = set(indicator_check_adopted("A")["dropped"]) | set(indicator_check_adopted("B")["dropped"])
    rec = [r for r in v6.load_baseline_full() if r["indicator"] not in dropped | {"R_B"}]
    sh = v6.compute_profile_splithalves(rec, group, n_splits=10, seed=42)
    return {c: {"n_selfmatch": v["n_selfmatch"], "pass_9_of_10": v["n_selfmatch"] >= 9,
                "median_r": v["median_r_splithalves"]} for c, v in sh.items()}
