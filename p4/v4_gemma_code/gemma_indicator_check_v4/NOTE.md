# Gemma-2-9B-it indicator check, P4 v4 (2026-12-10; prepared, NOT run)

Copied from `../llama_indicator_check_v1/` (frozen v6 runner + analysis with model constants,
single-BOS fix, pad/padding-side setup). Full diff: `diff -r ../llama_indicator_check_v1 .`
(source md5s in MD5SUMS.txt). Writes to `/root/aiemo/results/p4_gemma_indicator_check_v4/`
(raw: baseline_probs.csv, medium_validation.json, steering_effects.json (alpha, used by stage 2 and
naming_v4); analysis: probe_report_v6.json etc.); local_results under this code dir.

## Changes vs the Llama check
1. `p6v6_run_all.py`: `MODEL_ID = google/gemma-2-9b-it`, `REVISION = 11c9b309…`, `HIDDEN_DIM = 3584`,
   `STEER_LAYER = 39` (v4 layer rule, `p4_v4_layer_gemma/select_layer.json`), `MASSIVE_DIMS` read from
   `/root/aiemo/results/p4_main_gemma_v4/massive_dims.json` (stage 0), `OUT_DIR` v4 path.
2. Eager attention: `attn_implementation="eager"` in `load_model()` (Gemma-2 soft-capping).
3. System-role rule (v4): `build_prompt` (indicator prompts) and `compute_mean_norm` (alpha prompts)
   use one user message `SYSTEM_MSG + "\n\n" + user content` instead of system + user (the Gemma template
   rejects the system role). Identical to `main_gemma_v4/common.build_prompt_chat` (unit test
   `indicator_check_matches_common`). This changes frozen v6 code beyond constants. **Needs a prereg note.**
4. `p6v6_analysis.py`: paths only (results dir ×9 strings, local_results dir).
5. `run_llama_check.sh` -> `run_gemma_check.sh`: paths (stage-0 precondition on `p4_main_gemma_v4`).
Comments in `load_model`/encodes still say "Llama" (unchanged lines; behaviour is model-generic).
