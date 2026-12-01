# P3-Q training stage and freeze (Qwen2.5-7B-Instruct, 2026-12-01)

Published before any phase-A steering on the v4 validation tasks.

- Layer rule (design v5.1 §3): sanity gate max r_V = .953 (>= .90, passed); L* = 2; candidates {2, 4, 6} after clipping to [2, 26]; chosen layer 6 (split cosine .438).
- sun-matched: no k reached the recovery criterion at layer 6 -> H_VA_sun_matched treated as missing (registered handling).
- Direction set A: 36 directions (gate passed). `directions/directions_L6.npz`.
- Eligibility (run once, v3.3 tasks): 45/48 (excluded V22, V26, N33).
- Smoke finite-difference check: corr_random .998, g_ratio_alpha16 .998 (passed).
- Gradients, maps 1 and 2: 36 valid (V 17, N 19); training coverage gate (>= 22, V and N >= 8) passed.
- Freeze: `p3k_v4_freeze.py` unchanged (same seeds; its `design` field still names the v4.1 design file because the script is unchanged). Training capture: F .307, H_VA_sun .056; fit-matched capture range [.257, .307].
- Hashes: `../train_sha256.txt`; `frozen_q/SHA256SUMS`.
