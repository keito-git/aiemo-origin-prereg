# Gemma-2-9B-it main-run code, P4 v4 (2026-12-10; prepared, NOT run)

Copied from `../main_llama_v1/` (v2 pipeline for Llama-3.1-8B, including the deviation-2 fix
in `find_text_last_token_pos` / `_find_text_last_token_pos_offset`), then edited for
`google/gemma-2-9b-it` @ `11c9b309abf73637e4b6f9a3fa1e92e615547819`. Analysis rules are
unchanged (prereg v2.8: chat format, deviation 1 correlation PA as primary axes, NNLS, etc.).
Full diff: `diff -r ../main_llama_v1 .` (source md5s in MD5SUMS.txt).

Not copied: `*.bak_pre_dev2_20261208` (backups), `chain_llama_v2_01.sh`, `chain_llama_v2_02.sh`
(Llama chains; 02 would start naming_v3 for Llama), `download_model.sh` (Gemma is cached),
`MD5SUMS.txt`/`NOTE.md` (rewritten). Stage 1 and stage 3 files are kept but not used in v4.

## Changes vs main_llama_v1
1. Model constants (`common.py`): MODEL_ID, REVISION, `HIDDEN_DIM = 3584`, `STEER_LAYER = 39`,
   `N_FINAL_LAYER = 41` (42 blocks; checked against the cached config in the unit tests).
   Layer 39 = `chosen` of `/root/aiemo/results/p4_v4_layer_gemma/select_layer.json` (hidden_states
   index); used as STEER_LAYER exactly as OLMo's choice 6 became STEER_LAYER 6 (stage-0 directions at
   `hidden_states[39]`, steering/alpha hooks on `model.model.layers[39]`, = `hidden_states[40]`;
   same convention as OLMo/Llama, verified on a tiny Gemma-2 in the tests).
2. Eager attention: `ATTN_IMPLEMENTATION = "eager"` passed to `from_pretrained` in
   `common.load_model_and_tok` and `p4_directions.load` (Gemma-2 attention-logit soft-capping).
3. System-role rule (v4): `common.system_user_messages()`; with `SYSTEM_ROLE_SUPPORTED = False`
   `build_prompt_chat` builds ONE user message `SYSTEM_MSG + "\n\n" + context + "\n\n" + question`
   (the Gemma template raises "System role not supported"). Direction prompts (single user
   message) unchanged. Same rule in the indicator check (`../gemma_indicator_check_v4`).
4. Deviation 2b (`common.find_text_last_token_pos`, `p4_directions._find_text_last_token_pos_offset`):
   the deviation-2 `rfind` is bounded to the text before the template suffix (Gemma:
   `'<end_of_turn>\n'`, found with a sentinel message). Reason: on Gemma the NRC unigrams
   `end`, `of`, `turn`, `urn` (vad-ext NRC uses all unigrams) were found INSIDE `<end_of_turn>`, so the
   hidden state of the `<end_of_turn>` token was read. On all 117,822 unique direction stimuli
   (GoEmotions raw + sub400, EmoBank, NRC, contrasts_v1, candidate stimuli, D stimuli) the position
   is identical to deviation 2 except these 4 words (string-level scan; token-level unit test on 3,499
   stimuli). The same scan shows the Llama v2 run read NRC `id` inside `<|eot_id|>` (1 word); OLMo 0.
   **Needs a one-line prereg note (method fix).**
5. Paths: results `/root/aiemo/results/p4_main_gemma_v4`; indicator check
   `/root/aiemo/results/p4_gemma_indicator_check_v4` (`CHECK_DIR`), code `/root/aiemo/p4/gemma_indicator_check_v4`
   (`indicator_check_identifiability`); launchers, `chain_stage0_check.sh`, log `/root/aiemo/logs/p4_gemma_v4_chain.log`.
6. `launch_stage0.sh`: MODEL/REV, `LAYER=39`, results dir. `launch_stage2.sh`: no "STOP/publish" text; prints
   the axes_dev1 sha256 (v4 axis rule fixed in advance). `launch_stage1/3.sh`: paths only.
   `chain_stage0_check.sh`: Gemma paths, logs to the v4 chain log, `exit $rc` at the end.
7. `get_env_log` also records `attn_implementation` and `system_role_supported`.
8. Comments/prints: Llama -> Gemma (stage0_prep, stage1, stage2_group_a, stage3, stage4, p4_directions docstring).
9. `cpu_unit_tests.py`: constants test for Gemma (+ cached config, select_layer.json, paths);
   new tests: `gemma_system_role_merge`, `gemma_direction_last_token` (16 stimuli incl. leading/trailing
   whitespace, trailing newline, punctuation, 'end'/'of'/'turn'/'urn'/'model'/'user'), `dev2b_equals_dev2_elsewhere`,
   `gemma_answer_token_ids`, `gemma_self_report_single_bos`, `indicator_check_matches_common`
   (AST: constants + `build_prompt` of the indicator check = `common.build_prompt_chat`), `gemma2_hooks_tiny_cpu`
   (randomly initialised 4-block Gemma2ForCausalLM on CPU: hook output = hidden_states[L+1], final block is
   pre-norm, no-op hook = no hook, steering changes scores, logits soft-capped). Gemma tests fail (not skip)
   without the cached tokenizer. Result on 31109 (CPU): **48/48 passed**.
10. New `chain_gemma_v4.sh` (NOT started): unit tests -> stage 0 + check -> stage 2/dev1 (axes sha256 to log)
    -> `../naming_v4/launch_v4.sh gemma` -> `explore_vdg_unique.py`. Log `/root/aiemo/logs/p4_gemma_v4_chain.log`.

## Gemma facts checked (CPU, real tokenizer/config)
- hidden 3584, 42 layers, vocab 256000, final_logit_softcapping 30, attn softcapping 50, sliding window 4096.
- Tokenizer: pad `<pad>` (0) exists; default padding_side is left -> code sets right (as before).
- Template writes `<bos>`; default encode adds a second one -> all chat encodes use `add_special_tokens=False`
  (already in the Llama code); `apply_chat_template(..., return_tensors="pt")` (sun self-report) gives one BOS.
- Template trims message content (deviation 2 handles it).
- Answer tokens: `tok("Answer: d")[-1]` is the bare digit token (Gemma splits digits; `' 5'` = `'▁'`+`'5'`), which is
  exactly the token that follows `<start_of_turn>model\n`.
- transformers 4.57.6: Gemma2DecoderLayer returns a tuple; hooks handle tuple and tensor.
- Memory: the naming ratings keep 4,864 x 256,000 float32 log-probs on the GPU (~5.0 GB) + model (~18.5 GB).
