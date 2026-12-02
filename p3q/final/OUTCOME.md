# P3-Q outcome (Qwen2.5-7B-Instruct, 2026-12-02)

Phase-B steering started only after the phase-A prediction hash was public (commit f3c0ce1). The verdict file records predictions_sha256 = 8554fd55..., identical to the published hash. No deviation from the registered design v5.1.

## Registered decisions

- Main replication (v4.1 rules): **PASS_TASK_AND_DIRECTION_HOLDOUT**
  - F − H_VA_sun: S .128, 95% CI [.013, .241], p .015 (V .270, N −.014)
  - F − H_mag: S .285 [.123, .444], p .0004
  - F vs random: S_F .402, null q95 .222, p_emp .001
  - Holdout F_side − H_VA_sun: S .168 [.055, .283], p .002
- Principle (C2, primary): **REPLICATED**. Δ_fit .282 [.185, .379]. Strong criterion met (fit-matched mean .383 > random q95 .222).
- C1 (secondary): Spearman(x, y) within random subspaces .278 [.174, .325], passed.
- F > dirPC2 (secondary): S −.007 [−.139, .124], p .54, **not passed**.
- C3 (descriptive): F at the 80.5th percentile of the fit-matched subspaces (within 5–95).

## Registered outcome sentence (design v5.1 §5.4, row 2: the failed secondary part removed)

*Across two model families, low-dimensional structure derived from prior task sensitivity prospectively predicted unseen causal effects better than human affective semantics.* The clause "or representational geometry alone" is not supported in Qwen (F ≈ dirPC2).

## Secondary and descriptive (not decisions)

- By kind (mean z): V: F .705, F1 .767, H_VA_sun .435, H_mag .103. N: F .099, F1 .118, H_VA_sun .112, H_mag .131, F_Ntrain .222.
- Human envelope beat F (S −.175 [−.290, −.062]); mainly N.
- Δ_dim (F vs F1): −.041 [−.117, .029].
- Descriptive line over random + fit-matched: r .879; F residual −.11 SD; human candidates +0.8 to +4.3 SD; dirPC2 +4.7 SD.
- Measurement diagnostics (medians): even/odd r .898, τ .265 (Llama .054), effect SD .124, anchor cond F 2.27 / H_VA_sun 2.03 / random 2.04.

Hashes: `../final_sha256.txt`.
