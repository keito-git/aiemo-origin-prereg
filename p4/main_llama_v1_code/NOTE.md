# Llama main-run code v1 (2026-12-06; prepared before any Llama run, not yet run)

Copied from `../main_olmo_v1_4_code/` (OLMo v1.4, unchanged), then edited for Llama-3.1-8B-Instruct. Full diff: `diff -r ../main_olmo_v1_4_code .`. Analysis rules are unchanged (prereg v2.8: chat format, §5 PA reported + deviation 1 correlation PA as primary, R–V rule, NNLS, C/Ag-type no-name rule recomputed from this model's identifiability).

## Changes
1. Model constants (`common.py`, `launch_stage0.sh`): `meta-llama/Llama-3.1-8B-Instruct` @ `0e9e39f249a16976918f6564b8830bc894c89659` (HF API, 2026-12-06), hidden 4096, `STEER_LAYER = 13` (prereg §2), 32 blocks (final 31, unchanged). Stage 0 uses `LAYER=13`; there is no layer-selection step.
2. Paths: results `/root/aiemo/results/p4_main_llama_v1`, code `/root/aiemo/p4/main_llama_v1`, chain log `/root/aiemo/logs/p4_main_llama_v1_chain01.log`.
3. Indicator-check helpers renamed `olmo_check_*` → `indicator_check_*` (`OLMO_CHECK_DIR` → `CHECK_DIR`); they read `/root/aiemo/results/p4_llama_indicator_check_v1` and import `p6v6_analysis` from `/root/aiemo/p4/llama_indicator_check_v1`. Behaviour identical.
4. Single BOS. The Llama chat template writes `<|begin_of_text|>` and the Llama tokenizer adds another by default. Every batch encode of a chat-template string now passes `add_special_tokens=False` (`common.py` ×2, `stage0_prep.py`, `p4_directions.py` ×2). Without this, the direction encodes would read the token one position before the last text token, because that position is computed with `add_special_tokens=False`. On OLMo this is a no-op (checked on 32185, CPU: the OLMo tokenizer adds no BOS to the template string; 10 = 10 tokens), so OLMo results are unaffected and the two models are encoded the same way.
5. Launchers run python with `-u` (progress visible in the log; stage 3 on OLMo printed nothing for 7 h).
6. `chain_stage0_1.sh` → `chain_stage0_check.sh`: stage 0, then `../llama_indicator_check_v1/run_llama_check.sh`. Stage 1 of this pipeline is not used (as on OLMo; its r_SB used α = 0).
7. `launch_stage2.sh` also runs `stage2_dev1.py` (CPU) after stage 2, since the deviation-1 axes are primary.
8. New `download_model.sh`: pinned-revision download; the HF token is passed inline only (`HF_TOKEN='…' bash download_model.sh`), never written to disk; then an offline config/tokenizer check.
9. `cpu_unit_tests.py`: constants test for Llama; tokenizer tests renamed model-generic; new `single_bos_llama_tok` test (one BOS, last-text-token position, digits 1–9 single tokens). 41/41 pass locally; tokenizer tests skip until the model is cached.
10. Comments and printed headers say Llama instead of OLMo.

## Run order (after the model is downloaded)
`chain_stage0_check.sh` → read check report (dropped indicators, identifiability) → `launch_stage2.sh` → publish `axes_dev1.npz` sha256 in `p4/llama_axes_sha256.txt` and push → write `axes_published_dev1.txt` → `launch_stage3.sh`.
