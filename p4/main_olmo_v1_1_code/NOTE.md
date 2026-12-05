# OLMo main-run code v1.1 (2026-12-05, after stage 0, before any indicator or signature data)

v1 (`../main_olmo_v1_code/`) is kept unchanged. v1.1 fixes run-procedure errors only. No analysis rule, threshold, prompt text or direction changed. Stage 0 outputs (from v1) are reused as they are; stage 0 code is identical except the launcher step below.

Changes (full diff = `diff -r ../main_olmo_v1_code .`):
1. Input format. Stages 1–3 defaulted to `--format plain` and the launchers did not pass a format, so they would have run in plain text, against prereg v2.5 (chat). The default is now `chat` and the launchers pass `--format chat`. A stage 1 run had started in plain format; it was stopped during model loading, before any score was computed (log kept as `launch_stage1_aborted_plain_20261205.log`).
2. Stage 2 built its prompts once before loading the model, passing the string "NEED_TOK" as the tokenizer. In chat format this call would crash. The call is removed; prompts are built after model loading, as before.
3. `launch_stage1.sh` and `launch_stage2.sh` pointed to a non-existent `/root/aiemo/p3/code/wait_gpu_free.sh`. Now `/root/aiemo/code/wait_gpu_free.sh`, as in stages 0 and 3.
4. `launch_stage0.sh` did not call `extract_stimuli.py`, which `stage0_prep.py` requires. The step is added. In the actual run it was executed once by hand with the same command before stage 0 step 7 (stimuli_v3.json sha256 eab74593199ab9274ed9cbec17ebc3e546ee0cc89c5f81e4913939752c27cb45).
5. `chain_stage0_1.sh` now changes into this directory.

Stage 0 result (v1 code, chat format): 36 emotion directions; massive dims by rule = [514] (39.7× median), no borderline dims; candidate AUC gate 8/8 (min R .767, gate .70); max |cos| among candidates .598 (no merges). Hashes are in `stage0_DONE.json` on the server.
