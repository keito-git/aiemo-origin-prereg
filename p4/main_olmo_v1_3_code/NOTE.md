# OLMo main-run code v1.3 (2026-12-06, after the OLMo indicator check, before any candidate/emotion steering)

Built on v1.2 (`../main_olmo_v1_2_code/`, unchanged). One change: stage 2 drops the group-A indicators that fail the frozen v6 checks on OLMo, as prereg §3.3 requires ("落ちた指標はそのモデルで外す"). v1.2 would have stopped instead. Stage 3 keeps the strict v1.2 gate. It stops on any group-B failure until the handling of the failures below is decided and registered.

OLMo indicator check (`../olmo_indicator_check_v1/`, frozen v6 code; α = 1.0590):
- Validity: 14/15 (Ag_B fails).
- r_SB ≥ .70: 15/15.
- Medium baseline in range: 13/15. U_A (mean 7.90) and V_B (mean 0.96) are out of range.
- Adopted indicators:
  - Group A: S_A R_A V_A G_A A_A C_A Ag_A. U_A is dropped.
  - Group B: U_B S_B G_B A_B C_B. V_B and Ag_B are dropped.
- Identifiability, recomputed with the frozen v6 function, excluding R_B and the dropped indicators (self-match count out of 10 splits):
  - Group A: U 9, S 8, R 10, V 10, G 10, A 10, C 10, Ag 10.
  - Group B: U 10, S 10, R 10, V 10, G 10, A 10, C 8, Ag 0. Ag has no group-B indicator left.
  - The v6 report itself includes R_B in group B. The prereg excludes R_B, so those numbers are not used.
- Not decided by the prereg: how a candidate that misses 9/10 on a confirmation model is treated in naming (S in group A, C and Ag in group B). This does not affect stage 2, which extracts axes from emotion-direction signatures and does not use candidate identifiability. It must be decided and registered before stage 3.
