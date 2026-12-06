# OLMo main-run code v1.4 (2026-12-06; prereg v2.8 deviation 1, written before the deviation result was computed)

Built on v1.3 (`../main_olmo_v1_3_code/`, unchanged). Full diff: `diff -r ../main_olmo_v1_3_code .`.

1. `stage2_dev1.py` (new, CPU only). It re-extracts the group-A axes from the saved stage-2 signatures, using the correlation-based parallel analysis with sequential stopping (`common.pca_parallel_analysis_corr`, prereg v2.8 §6.4). Outputs get new names (`axes_dev1.npz`, `axes_meta_dev1.json`, `pca_result_a_dev1.json`, `stage2_dev1_DONE.json`). The §5 outputs (`axes.npz` etc., 7 axes) are kept unchanged and are reported as the registered result.
2. Stage 3 uses the dev1 axes. It checks `axes_published_dev1.txt` (commit hash + sha256 of `axes_dev1.npz`) both in the launcher and in the script.
3. Stage 3 uses the adopted group-B indicators: U_B S_B G_B A_B C_B (V_B and Ag_B dropped, prereg v2.7).
4. Stage 3 naming. Candidates below 9/10 identifiability in group B on OLMo (C 8/10, Ag 0/10, recomputed with the frozen v6 function excluding R_B and the dropped indicators) get no name on OLMo (prereg v2.8). They stay as rivals in gate 2. An axis whose name would involve them becomes `unnamed_nonidentifiable_candidate`; the original name is kept in `final_name_before_nonnameable_rule`.

Tests: on synthetic two-factor data, the correlation PA retains 2 components. All scripts compile on the server, and the identifiability helper reproduces the registered counts (C 8, Ag 0, others 10).
