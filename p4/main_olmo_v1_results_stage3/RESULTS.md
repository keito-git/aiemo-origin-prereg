# OLMo stage 3 results (group B naming; prereg v2.8, code v1.4)

Run: 2026-12-06 04:01–11:12 UTC on /root/aiemo/p4/main_olmo_v1_4, exit 0. Axes: axes_dev1.npz (sha256 1d4065f5…, published in 668f27e). All 18 files below match the hashes in stage3_DONE.json.

## Confirmatory result (registered rules)
Axis 0 (the single dev1 axis): **unnamed**.

| Step | Result |
|---|---|
| Carry-over to group B | pass: R² = .319 vs null 95th .070 |
| Gate 1 (Spearman ≥ .60) | pass: A .8, R .8, V .8 (tie); Ag −.6, C −.2, G −.3, S −.8, U −.9 |
| Gate 2 (scenario bootstrap B = 10,000, Holm) | fail: R p = .821, V p = .767 not rejected; U, S, G, Ag p < .001; C p = .007 |
| Gate 3 (> 95th pct of 1,000 random dirs) | fail: .80 vs .90 |
| R–V difference regression | β = 3.04, 95% CI [−1.55, 5.27], not separated |
| Bidirectional check (§6.1, candidate A) | fail: score −34.55 vs random 95th 17.66 |
| Cat descriptive (own-label Δrating > random 95th) | 15/27 (55.6%) |

Group B indicators used: U_B S_B G_B A_B C_B. C and Ag are not nameable on OLMo (prereg v2.8); this rule did not bind.

## Notes for the report
1. Tie in gate 1. A, R and V tie at r = .80. The code takes the first in candidate order (A). The prereg does not define tie-breaking. The naming outcome does not depend on it: gate 2 fails for any of the three (the other two are not rejected), and gate 3 fails for all. Only the bidirectional check used A.
2. Gate 3 resolution. With five group-B indicators, Spearman r takes steps of 0.1 and the random 95th percentile is .90, so only a perfect rank match (1.0) passes. This is a power limit of the group-B design on OLMo (V_B and Ag_B dropped), reported as such; the decision is not changed.

## Exploratory (not registered; computed after the run from the saved arrays)
Bidirectional score with the same formula for every candidate and for the axis itself (random 95th 17.66, 5th −29.85): V 56.31, Ag 26.30, R 16.60, U 7.89, G 7.29, C −20.28, A −34.55, S −46.25; axis direction 98.60. Steering along the axis raises the valence rating by 1.32 and the arousal rating by 0.40. In the rating readout, the axis behaves like the V candidate, not like A.
