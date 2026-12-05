# OLMo main-run code v1.2 (2026-12-06, before any group-A or group-B signature)

Built on v1.1 (`../main_olmo_v1_1_code/`, kept unchanged). An independent audit of stages 2–3 against prereg v2.5 found the problems below. All fixes were made before any candidate or emotion direction was steered on OLMo. No threshold, prompt text, direction or scenario changed. Full diff: `diff -r ../main_olmo_v1_1_code .`.

Stage 2
1. Stage 1 gate removed. Stage 2 required the stage-1 marker, but that stage 1 is invalid (its r_SB was computed with α = 0, giving NaN). Stage 2 now requires instead that the OLMo indicator check (`../olmo_indicator_check_v1/`, frozen v6 code) passes for group A. Every group-A indicator must be valid, have r_SB ≥ .70 and a medium baseline in range, and every candidate must reach ≥ 9/10 self-match. Stage 3 does the same for group B. If any of these fails, the run stops. Dropping indicators is not implemented and would need a separate, pre-specified change.
2. α. Prereg §3.3 v2.5 says α is computed "as in v6". v6 uses 0.2 × the mean last-token norm at layer 6 of system + scenario chat prompts (no question, no generation prompt) for 60 medium scenarios. v1.1 instead used the full indicator prompt with the generation prompt. Stage 2 now takes α from the OLMo indicator check, which ran the v6 code. Stage 3 reads it from stage 2's `alpha.json`, as before.

Stage 3 (naming, §6)
3. R–V pair. v6 has one pair at ≥ .70 in both groups: R–V. When the best candidate is R or V, the pair is now treated as one unit:
   - The other member is not a rival in gate 2.
   - If gates 1–3 pass, the difference regression decides between R and V. The axis group-B signature is regressed without intercept on sig(R) − sig(V), and the 95% CI comes from the same scenario bootstrap as gate 2 (§6.1, B = 10,000).
   - If the CI is below 0 (V side), the axis gets a V name. If the CI is above 0 (R side) or includes 0, the axis is "R/V type". R never gets a standalone name.
   - v1.1 applied the pair rule only when R was best. It bootstrapped over the 7 indicators, and it chose the side by comparing Spearman r instead of the sign of β.
4. Mixed axis (gates 1 and 3 pass, gate 2 fails). It is named by the top two coefficients of a non-negative least-squares regression of e on the candidate signatures, each scaled to unit norm. NNLS gives the sparse, non-negative solution. v1.1 used the top two Spearman r. In mixed names R is shown as "RV".
5. The publication gate (`axes_published.txt`: commit hash + axes sha256 matching `axes.npz`) is now also checked inside `stage3_group_b.py`, not only in the launcher.
6. The bidirectional check uses the candidate the axis is named after (V after an R–V split).

Not changed, reported:
- When the baseline SD of an indicator is 0, its signature is set to 0 (v1.1 behaviour). This is rare; any such case will be reported.
- §8 robustness analyses are not implemented yet. They are not used for decisions.

Tests: new functions tested on synthetic data (NNLS top 2; R–V split into V side, R side and not separated; gate blocks a failing group). The existing CPU unit tests pass 40/40 on the server.
