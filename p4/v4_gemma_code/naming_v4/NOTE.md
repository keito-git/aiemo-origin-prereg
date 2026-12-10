# P4 naming code, v4 copy for Gemma-2-9B-it (2026-12-10; prepared, NOT run)

Copied from `../naming_v3/` (v3 naming code, run on Qwen/OLMo/Llama). v4 adds the model
`gemma` (role "confirmation"). Outputs: `/root/aiemo/results/p4_naming_v4_<model>/` (gemma:
`p4_naming_v4_gemma`); nothing is written to the v3 result dirs. The analysis still reads the v3
Qwen stage (`/root/aiemo/results/p4_naming_v3_qwen/qwen_stage.json`, R–V pair rule, D–V flag).
Full diff: `diff -r ../naming_v3 .` (source md5s in MD5SUMS.txt). Run: `bash launch_v4.sh gemma`
(called by `../main_gemma_v4/chain_gemma_v4.sh`), then `P4V3_MODEL=gemma python explore_vdg_unique.py`.

Not copied: `*.bak*`, `chain_v3_0*.sh`, `prereg_v3_published.txt`, `final_decision_v3.py` (writes
`p4_naming_v3_final.json`; v3-only), `launch_qwen_stage0.sh`, `download_model.sh`, and the Llama v2
launchers that naming_v3 carried but did not use (`launch_stage0..3.sh`, `chain_stage0_check.sh`).

## Changes vs naming_v3
1. `model_config.py`: new `gemma` entry (google/gemma-2-9b-it @ 11c9b309…, hidden 3584, steer 39, final 41,
   input `p4_main_gemma_v4`, alpha `p4_gemma_indicator_check_v4/raw/steering_effects.json`, check dir,
   role confirmation); new keys `system_role` (False only for gemma) and `attn_implementation` ("eager" only for
   gemma; None = transformers default as in v3); `OUT_DIR = p4_naming_v4_<model>`; `QWEN_OUT_DIR` unchanged (v3).
2. `common.py`: = `../main_gemma_v4/common.py` (deviation 2 + 2b fix, system-role rule, eager attention) with the
   model constants, `RESULTS_DIR = INPUT_DIR`, `CHECK_DIR`, `SYSTEM_ROLE_SUPPORTED`, `ATTN_IMPLEMENTATION` from
   model_config (as naming_v3 did). naming_v3/common.py predated deviation 2 (`find`), so `build_d_direction.py`
   (via stage0_prep) now uses deviation 2/2b. `indicator_check_identifiability` path chosen by model.
3. `p4_directions.py`, `stage0_prep.py`, `stage1_indicator.py`, `stage2_dev1.py`, `stage2_group_a.py`,
   `stage3_group_b.py`, `stage4_promotion.py`, `extract_stimuli.py`, `cpu_unit_tests.py`: = main_gemma_v4 versions
   (naming_v3 had the Llama v2 copies; only comments, deviation 2/2b and eager loading differ).
   Note: `p4_directions.load` here always uses eager attention (not used by the naming scripts).
4. `run_ratings_v3.py`: for gemma the axes-publication gate (`axes_published_dev1.txt` with commit hash) is
   replaced by recording `axes_dev1.npz` sha256 in `OUT_DIR/axes_dev1_sha256_v4.json` (resume stops if it
   changes). v4 axis rule is fixed in advance: `v3_common.select_axis` (unchanged) for any model other than
   olmo = argmax |cos(axis, sun_V)|, sign so that cos > 0.
5. `analyze_v3.py`: for gemma, group B is optional. Stage 3 (group B) is not run in v4 and `run_group_b_d.py`
   needs v2 stage-3 outputs, so without `group_b_v3_DONE.json` condition 3 is None and `decide_v_type`
   (unchanged) gives at most `V_type_without_groupB`. Other models unchanged.
6. `launch_v3.sh` -> `launch_v4.sh`: naming_v4 code dir, v4 output dir, log `/root/aiemo/logs/p4_naming_v4_<m>.log`,
   no group_b step for gemma.
7. `explore_vdg_unique.py`: copied from `../naming_v3_explore/` (md5 08aff10aebd3b2bc85948a4bcbef3ec0); only change
   `sys.path.insert(0, "/root/aiemo/p4/naming_v3")` -> `".../naming_v4"`; model by `P4V3_MODEL=gemma`. Diff:
   ```
   -sys.path.insert(0, "/root/aiemo/p4/naming_v3")
   +sys.path.insert(0, "/root/aiemo/p4/naming_v4")
   ```
8. `cpu_unit_tests_v3.py`: the real-file selection test uses the server paths when the local repo paths are absent;
   v4 tests added: gemma config, gemma axis rule, scenario file reproduction, real-tokenizer rating prompts (4,864:
   merged system message, one BOS, 60–82 tokens), emotion token ids (713, no digits), decision without group B,
   explore diff. Unchanged: v3 files `analyze_v3` logic otherwise, `v3_common.py`, `select_scenarios_v3.py`,
   `build_d_direction.py`, `run_group_b_d.py`, `D_desirability_stimuli_v1.json`, `emotion_words_p3k.txt`.

## Checks (CPU, 31109, 2026-12-10)
- `P4V3_MODEL=gemma cpu_unit_tests_v3.py` 26/26; `P4V3_MODEL=gemma cpu_unit_tests.py` 48/48.
- 152 scenarios: `select_scenarios_v3.main()` into a temp dir gives sha256
  `62fb805328e1fbad0297a12104c325bc8a44f4cd80deb6089c33a1e2276f0e96`, byte-identical to the v3 qwen/olmo/llama files.
- Integration (temp copy of the v3 Llama outputs, `P4V3_MODEL=gemma` code path, INPUT_DIR = p4_main_llama_v1):
  `analyze_v3` reproduces v3 Llama `naming_v3.json` exactly for raw, residual, bidirectional, robustness,
  nonemotional, selectivity (group B None -> decision conditions identical except `3_groupB_gate1: None`), and
  `explore_vdg_unique.json` is identical to the v3 Llama file.
