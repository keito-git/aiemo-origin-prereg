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
