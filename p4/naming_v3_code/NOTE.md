# P4 v3 naming code (prereg v3 draft 2026-12-06; NOT run, NOT committed by the author)

Spec: `02_設計/06_事前登録_v3_draft_20261206.md`. Built from `../main_llama_v1_code/` (single-BOS fix,
`python -u`, generic `indicator_check_*`), whose files are kept and reused. The model is chosen by
`P4V3_MODEL=qwen|olmo|llama` (`model_config.py`); `common.py` now reads its model constants from there
(only change to `common.py`, besides docstrings). Server location: `/root/aiemo/p4/naming_v3/`.
Outputs: `/root/aiemo/results/p4_naming_v3_<model>/`; final: `/root/aiemo/results/p4_naming_v3_final.json`.

## Spec → code
| Spec | Code |
|---|---|
| §1 axis: OLMo axis 0; Llama argmax \|cos(axis, sun_V)\| | `v3_common.select_axis` (Llama sign set so cos > 0; flip also applied to loadings and group B) |
| §1 confirmation = Llama V_type + OLMo V_type | `v3_common.final_hv`, `final_decision_v3.py` (also checks identical scenario files) |
| §2 D direction (160 pairs, 100/60, AUC ≥ .70, massive dims zeroed), cos(D, candidates) | `build_d_direction.py` (reuses `stage0_prep.build_candidate_directions`); stimuli copied to `D_desirability_stimuli_v1.json` here, sha256 recorded |
| §3 32 ratings (29 v2 + 3 non-emotional, verbatim) | `v3_common.NONEMO_QUESTIONS`, `run_ratings_v3.build_v3_prompts` (v2 builder for the 29) |
| §3 152 scenarios (exclude v2 bidi 60, 19/candidate, seed 20261206) | `v3_common.select_scenarios_v3`, `select_scenarios_v3.py` (re-derives the v2 draw as a check) |
| §3 signature = mean Δ / SD over 1,000 random | `v3_common.weighted_means`, `scale_by_random` |
| §3 raw (29) and residual (27, OLS with intercept on NRC VAD v2.1 valence) | `v3_common.emo_index`, `residualize_on_valence`, `load_nrc_valence` (fails on a missing label; all 27 present on the server) |
| §3 non-emotional ratings: descriptive, > random 95th | `analyze_v3.naming_stage` → `nonemotional` (|sig| vs 95th pct of |random sig|) |
| §4 gates 1–3 (9 candidates incl. D), gate 2 stratified bootstrap B = 10,000, Holm | `v3_common.observed_gates`, `bootstrap_gate2`, `holm_pass`, `name_signature` |
| §4 R–V pair from the Qwen raw correlation ≥ .70; difference regression | `analyze_v3.qwen_stage` (`pairs_for_naming`), `v3_common.rv_side`, `name_from_gates` |
| §5 conditions 1–4, 保留 | `v3_common.decide_v_type` (`hold` = 保留) |
| §5.3 group B gate 1 r(e, V) ≥ .60; gates 2–3 descriptive with D | `run_group_b_d.py` (re-measures the signed axis + 9 candidates under one baseline; checks vs v2), `analyze_v3.group_b` |
| §5.4 bidirectional (v2 §6.1, X = V) | `v3_common.bidi_score` (= `common.compute_bidi_axis_scores_batch`, tested) |
| §6.1 Qwen: split-half 10, ≥ 9/10; participation ratio; PC1; D–V flag | `v3_common.split_half_identifiability`, `participation_ratio`; `analyze_v3.qwen_stage`; Qwen directions by `launch_qwen_stage0.sh` |
| §6 robustness (KL + norm; emotion-word probability) | `run_ratings_v3.run_direction_v3` stores per-prompt KL, final-norm change, emotion-word mass; `analyze_v3` → `robustness` |
| §6 descriptives (V-only vs all-moving ratings; R–V CI width) | `v3_common.selectivity_table`; `rv_side` (`ci_width`) |
| Checkpoint/resume | `run_ratings_v3.py` saves the random loop every 20 directions; resume recomputes and checks the baseline |

## Choices the draft leaves open (made here; to be written into the prereg or changed)
1. Gate 3 null = r(e, rand_k) (draft wording). v2 code used r(rand_k, X); both are required (prereg v3 draft §8-1; fixed after the independent audit).
2. Residualization applies to the scaled signature (after dividing by the random SD), per direction, including inside the bootstrap.
3. The R–V pair rule (from the Qwen raw signature) is applied to both the raw and the residual signatures.
4. D fails its AUC gate → D is dropped from the candidates and the decision is `not_testable_D_invalid`.
5. D–V "distinguishable" = D and V each self-match ≥ 9/10 on the raw signature (split-half, Spearman).
6. Participation ratio: primary rows = 36 emotion + 9 candidate directions (raw signature); the 1,000 random directions are reported too. "≤ 2" uses the primary.
7. Split-half: halves within each candidate stratum (9/10 per stratum); random SD recomputed per half.
8. Llama axis sign: flipped so cos(axis, sun_V) > 0; group B re-measured for the signed axis.
9. Emotion-word probability = total next-token probability (rating answer position) of the first sub-token of the 213 words in `emotion_words_p3k.txt` (EMOTION_WORDS of `p3_k/code_v33/build_p3k_stimuli.py`; the draft's D check used a 171-word list), each with/without a leading space and capitalized; digit tokens removed.
10. KL/norm and emotion-word controls: each direction's 29-dim signature is regressed (OLS, intercept) on its own per-rating mean covariates; gates 1 and 3 recomputed (descriptive).
11. Non-emotional ratings "beyond random 95th": two-sided, |sig| > 95th pct of |random sig|.
12. Mixed axes (gates 1, 3 pass, gate 2 fails): v2 NNLS top-2 naming kept.
13. Gate 1 ties: argmax takes the first in candidate order (v2 AUC order + D); ties are listed.
14. Group B descriptive gate 2 seed BOOT_SEED+11; raw/residual gate 2 seeds BOOT_SEED, BOOT_SEED+1.
15. The draft's "R–V power from saved data" cannot be bootstrapped (v2 saved only scenario means for the 29 ratings); the v3 run reports the CI width.

## Tests
`P4V3_MODEL=olmo python cpu_unit_tests_v3.py` → 19/19 (synthetic: selection, real v2 files, residualization,
NRC loader, stratified bootstrap, planted V-type passes raw+residual, null fails gate 3, V = D fails gate 2,
R–V rule both ways, gate-3 null, Spearman vs scipy, Holm, decision incl. 保留, split-half, PR, pairs,
bidi vs v2, prompt layout, axis choice). Inherited `cpu_unit_tests.py` with `P4V3_MODEL=llama` → 41/41
(its constants test expects layer 13, so run it with llama).

## Runtime (from v2: 1,740 prompts × 1,000 directions = 21,271 s on OLMo → 12.2 ms per prompt·direction)
4,864 prompts × (1,000 random + 46 named) ≈ 5.09 M → ≈ 17 h per model, plus ~5–10% for the per-prompt KL
(CPU) → about 18–19 h each for OLMo and Llama, similar for Qwen (+ Qwen stage 0, ~1–2 h).
Group B (10 directions × 150 prompts) < 10 min. Analysis < 10 min.

## Order on the server
1. Copy this dir to `/root/aiemo/p4/naming_v3/`.
2. `bash launch_qwen_stage0.sh` then `bash launch_v3.sh qwen`.
3. `bash launch_v3.sh olmo`; after the v2 Llama run (stage 3 done): `bash launch_v3.sh llama`.
4. `python final_decision_v3.py`.


## Fixes after the independent audit (2026-12-06)
1. Gate 3 requires r(e,X) above both nulls (§8-1); unit test checks a case where only null (b) binds.
2. When D and V are not distinguishable on Qwen, the per-model decision is overwritten to `not_testable_DV_indistinguishable` (original kept in `decision_before_dv_rule`).
3. Resume stops if axis_choice or the named-direction list differs from the saved run.
4. BOOT_SEED use documented in code.
