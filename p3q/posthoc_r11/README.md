# Post-hoc analyses after external review 11 (not preregistered; 2026-12-02)

Run after the Qwen outcome was public (commit 2c3be16), on published files only. No new model runs. Script: `p3q_posthoc_r11.py` (same y, x, anchors and bootstrap seeds as `p3q_principle.py`; within-kind bootstrap).

## (1) C2 and C1 within kind

| | Llama V | Llama N | Qwen V | Qwen N |
|---|---|---|---|---|
| C2 Δ_fit | 1.145 [.984, 1.286] | .910 [.754, 1.069] | .529 [.345, .709] | .035 [−.047, .119] |
| C1 Spearman (x = all-task capture) | .352 [.285, .406] | .297 [.161, .367] | .245 [.158, .296] | .188 [.051, .235] |
| C1 Spearman (x = same-kind capture) | .392 [.324, .443] | .237 [.150, .287] | .276 [.175, .330] | .135 [.017, .191] |
| F percentile in fit-matched | 83 | 60 | 83 | 50 |

## (2) Two-factor description (random + fit-matched subspaces, all tasks)

x_grad = capture of the training-task gradients; x_dir = capture of the steering-direction set D_A.

| | Llama | Qwen |
|---|---|---|
| R² spline(x_grad) | .909 | .774 |
| R² spline(x_grad) + x_dir | .923 | .822 |
| partial R² of x_dir | .158 | .214 |
| slope of x_dir [subspace bootstrap] | 3.77 [3.10, 4.40] | 2.20 [1.93, 2.47] |
| within random: Spearman(y, x_dir) / (y, x_grad) | .421 / .367 | .478 / .278 |
| within random: partial Spearman(y, x_dir given x_grad) | .402 | .471 |
| corr(x_grad, x_dir) | .75 | .66 |
| x_grad range | .008–.754 | .026–.307 |

Human candidates and dirPC2 mostly lie outside the x_dir range of the fitted subspaces (.02–.13; dirPC2 ≈ .40), so their two-factor residuals are extrapolations and are not interpreted.

## (3) Dynamic range by kind (medians over tasks, main targets)

| | Llama V | Llama N | Qwen V | Qwen N |
|---|---|---|---|---|
| effect SD | .234 | .107 | .200 | .096 |
| even/odd r | .998 | .992 | .944 | .877 |
| Spearman–Brown reliability | .999 | .996 | .971 | .934 |
| signal SD / noise SD | .234 / .008 | .107 / .008 | .198 / .036 | .093 / .029 |
| ceiling of r (sqrt reliability) | 1.00 | 1.00 | .985 | .967 |
| F (mean z) | 1.43 | 1.04 | .71 | .10 |

## (4) First-order account: effect-weighted capture x_M (exploratory, 2026-12-02)

`p3q_theory_metric_capture.py`; results `llama_theory_metric.json`, `qwen_theory_metric.json`. x_M(U) = mean_t ||D_A^T U U^T c_t||^2 / ||D_A^T c_t||^2 over training gradients. Within-random Spearman with y (x_grad / x_dir / x_M): Llama .37 / .42 / .46, Qwen .28 / .48 / .44. Spline R^2 over random + fit-matched: Llama .909 / .767 / .920, Qwen .774 / .612 / .807.

## (5) Subspace dimension k = 1..4 (exploratory, 2026-12-02)

`p3q_k_sweep.py`; results `llama_k_sweep.json`, `qwen_k_sweep.json`. Gradient-derived top-k of C and direction-geometry top-k of D_A, same anchors and targets. Qwen N scores stay at or below .20 for every k.

## (6) Residual effect energy r_M and leave-one-domain-out (exploratory, after external review 13, 2026-12-02)

`p3q_review13_analyses.py`; results `llama_review13.json`, `qwen_review13.json`. r_M(U) = mean_j ||D_A^T (I - UU^T) g_j||^2 / ||D_A^T g_j||^2 (the quantity bounded by Proposition 1). Within-random Spearman with y: Llama -.68, Qwen -.51; spline R^2 over random + fit-matched: .95, .83. Leave-one-domain-out F_{-d} (training tasks of domain d removed) on the test tasks of domain d: S Llama 1.23, Qwen .39 (F: 1.24, .40); F_{-d} - H_VA_sun .57 [.45, .69], .11 [.01, .23].
