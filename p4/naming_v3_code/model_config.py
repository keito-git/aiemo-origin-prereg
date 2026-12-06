"""
model_config.py – model switch for the P4 v3 naming run (prereg v3 draft, 2026-12-06).

Select the model with the environment variable P4V3_MODEL = qwen | olmo | llama.
Every script (and common.py) reads its model constants and paths from here.

INPUT_DIR holds the directions made before v3 (emotion directions, candidate
directions, random directions, massive dims, axes):
  olmo  : the v2 OLMo run (p4_main_olmo_v1), unchanged.
  llama : the v2 Llama run (p4_main_llama_v1), after its stage 3.
  qwen  : built for v3 by launch_qwen_stage0.sh (same stage-0 code, Qwen constants),
          because no chat-format Qwen candidate/emotion directions at layer 6 exist.
OUT_DIR holds every v3 output.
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
OUT_DIR       = Path(f"/root/aiemo/results/p4_naming_v3_{MODEL}")
# Qwen-stage outputs that the OLMo/Llama analysis reads (R–V pair rule, D–V flag)
QWEN_OUT_DIR  = Path("/root/aiemo/results/p4_naming_v3_qwen")
