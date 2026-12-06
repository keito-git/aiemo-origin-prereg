# Llama indicator check v1 (2026-12-06; prepared, not yet run)

Prereg v2.8 §3.3/§6.2: the frozen v6 checks (medium baseline range, validity, r_SB ≥ .70, identifiability ≥ 9/10 per group) run on each confirmation model before any candidate or emotion steering. Copied from `../olmo_indicator_check_v1/` (frozen v6 runner + analysis with model constants). Full diff: `diff -r ../olmo_indicator_check_v1 .`.

## Changes vs the OLMo check
1. `MODEL_ID = meta-llama/Llama-3.1-8B-Instruct`, `REVISION = 0e9e39f2…`, hidden 4096.
2. `STEER_LAYER = 13` (prereg §2). §6.2 lists only model, hidden size, massive dims and output paths as constants to change, because the OLMo layer equals the v6 layer (6). For Llama the layer must change too; α is computed at layer 13. **Needs a one-line prereg note before running.**
3. `MASSIVE_DIMS` is read from `/root/aiemo/results/p4_main_llama_v1/massive_dims.json` (rule, stage 0) instead of being hard-coded. `run_llama_check.sh` stops if stage 0 is not done and logs the dims.
4. Output paths `p4_llama_indicator_check_v1` (raw, analysis, local_results).
5. Single BOS: the two batch encodes of chat-template strings pass `add_special_tokens=False` (same reason as main code NOTE item 4; no-op on OLMo and Qwen). This changes the frozen code beyond constants. **Needs a prereg note (修正) before running.** Without it, the indicator prompts would start with two BOS tokens on Llama only.
6. `run_olmo_check.sh` → `run_llama_check.sh` (python `-u`, stage-0 precondition).

## Added in the main-thread audit (2026-12-06)
- `load_model()`: set `pad_token = eos_token` when the tokenizer has none, and `padding_side = "right"`. The Llama tokenizer has no pad token, so `padding=True` would fail; the last-token reads assume right padding. Same setting as `main_llama_v1_code/common.py`. No effect on models that already have a pad token and pad on the right.
