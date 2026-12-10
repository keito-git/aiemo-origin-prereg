"""
model_config.py – model switch for the P4 naming run, v4 copy (naming_v4, 2026-12-10).
Copied from naming_v3; v4 adds the gemma entry (Gemma-2-9B-it, confirmation model).

Select the model with the environment variable P4V3_MODEL = qwen | olmo | llama | gemma.
Every script (and common.py) reads its model constants and paths from here.

INPUT_DIR holds the directions made before v3 (emotion directions, candidate
directions, random directions, massive dims, axes):
  olmo  : the v2 OLMo run (p4_main_olmo_v1), unchanged.
  llama : the v2 Llama run (p4_main_llama_v1), after its stage 3.
  gemma : the v4 Gemma run (p4_main_gemma_v4: stage 0 + stage 2/dev1; no stage 3).
  qwen  : built for v3 by launch_qwen_stage0.sh (same stage-0 code, Qwen constants),
          because no chat-format Qwen candidate/emotion directions at layer 6 exist.
OUT_DIR holds every output of this copy: /root/aiemo/results/p4_naming_v4_<model>
(v3 outputs in p4_naming_v3_<model> are never written from here). The Qwen stage that
analyze_v3.py reads (R–V pair rule, D–V flag) is the v3 Qwen run (QWEN_OUT_DIR).

system_role: False -> the system message is merged into the user message
(SYSTEM_MSG + "\n\n" + user content; Gemma-2's template rejects the system role).
attn_implementation: None -> transformers default (as in v3); Gemma-2 needs "eager".
"""
from __future__ import annotations

import os
from pathlib import Path

_CONFIGS: dict[str, dict] = {
    "qwen": {
        "model_id": "Qwen/Qwen2.5-7B-Instruct",
        "revision": "a09a35458c702b33eeacc393d103063234e8bc28",
        "hidden_dim": 3584,
        "steer_layer": 6,
        "n_final_layer": 27,          # 28 transformer blocks (0..27)
        "input_dir": "/root/aiemo/results/p4_naming_v3_qwen/stage0",
        # alpha: frozen v6 indicator probe on Qwen (chat format, layer 6) – the v6 rule
        "alpha_json": "/root/aiemo/results/p4_indicator_probe_v6/raw/steering_effects.json",
        "check_dir": None,            # Qwen is the discovery model: no group B in v3
        "role": "discovery",
        "system_role": True,
        "attn_implementation": None,
    },
    "olmo": {
        "model_id": "allenai/OLMo-2-1124-7B-Instruct",
        "revision": "470b1fba1ae01581f270116362ee4aa1b97f4c84",
        "hidden_dim": 4096,
        "steer_layer": 6,
        "n_final_layer": 31,
        "input_dir": "/root/aiemo/results/p4_main_olmo_v1",
        "alpha_json": "/root/aiemo/results/p4_olmo_indicator_check_v1/raw/steering_effects.json",
        "check_dir": "/root/aiemo/results/p4_olmo_indicator_check_v1",
        "role": "replication",
        "system_role": True,
        "attn_implementation": None,
    },
    "llama": {
        "model_id": "meta-llama/Llama-3.1-8B-Instruct",
        "revision": "0e9e39f249a16976918f6564b8830bc894c89659",
        "hidden_dim": 4096,
        "steer_layer": 13,
        "n_final_layer": 31,
        "input_dir": "/root/aiemo/results/p4_main_llama_v1",
        "alpha_json": "/root/aiemo/results/p4_llama_indicator_check_v1/raw/steering_effects.json",
        "check_dir": "/root/aiemo/results/p4_llama_indicator_check_v1",
        "role": "confirmation",
        "system_role": True,
        "attn_implementation": None,
    },
    "gemma": {
        "model_id": "google/gemma-2-9b-it",
        "revision": "11c9b309abf73637e4b6f9a3fa1e92e615547819",
        "hidden_dim": 3584,
        "steer_layer": 39,            # v4 layer rule: p4_v4_layer_gemma/select_layer.json chosen 39
        "n_final_layer": 41,          # 42 transformer blocks (0..41)
        "input_dir": "/root/aiemo/results/p4_main_gemma_v4",
        "alpha_json": "/root/aiemo/results/p4_gemma_indicator_check_v4/raw/steering_effects.json",
        "check_dir": "/root/aiemo/results/p4_gemma_indicator_check_v4",
        "role": "confirmation",
        "system_role": False,         # template rejects the system role (v4 rule: merge)
        "attn_implementation": "eager",
    },
}

MODEL = os.environ.get("P4V3_MODEL", "").strip().lower()
if MODEL not in _CONFIGS:
    raise RuntimeError(
        f"Set P4V3_MODEL to one of {sorted(_CONFIGS)} (got {MODEL!r}).")
CFG = _CONFIGS[MODEL]

MODEL_ID      = CFG["model_id"]
REVISION      = CFG["revision"]
HIDDEN_DIM    = CFG["hidden_dim"]
STEER_LAYER   = CFG["steer_layer"]
N_FINAL_LAYER = CFG["n_final_layer"]
INPUT_DIR     = Path(CFG["input_dir"])
ALPHA_JSON    = Path(CFG["alpha_json"])
CHECK_DIR     = Path(CFG["check_dir"]) if CFG["check_dir"] else None
ROLE          = CFG["role"]
SYSTEM_ROLE   = CFG["system_role"]
ATTN_IMPL     = CFG["attn_implementation"]
OUT_DIR       = Path(f"/root/aiemo/results/p4_naming_v4_{MODEL}")
# Qwen-stage outputs that the OLMo/Llama analysis reads (R–V pair rule, D–V flag)
QWEN_OUT_DIR  = Path("/root/aiemo/results/p4_naming_v3_qwen")
