# P5 v3 Preregistration: Does alignment with valence decide how far a learned emotional role generalizes?

- Date: 2027-01-02. Committed before any main-experiment run starts (the queue waits for a flag created after this commit).
- Project 5 of the program "AI emotion structure differs from human emotion taxonomy". Plan: `00_研究計画/10_研究計画_v3_20270102.md` (PI's project folder). All earlier P5 results (pilots 1-10, the linearity control) are exploratory and are not part of this test.
- Code: `p5/train/run_v3main_queue.sh`, `p5/design/v3_configs.py`, `p5/train_data/config_v3_*.json`, `p5/train/train_lora.py`, `p5/measure/measure_theta.py` (all at this commit).

## 1. Hypothesis

H2' (primary). We teach the same six emotions new decision roles of the same overall strength. The more the role assignment is aligned with valence, the more the learned roles spread to the untaught emotions beyond what the linearity of the measurement predicts.

Exploratory basis (not evidence for H2'): in pilots 8-9 and the linearity control, the valence-aligned assignment (9b) gave a higher prediction correlation for untaught emotions than for non-emotion directions in 5 of 5 model-seed pairs; the non-aligned assignment (8) did so in 1 of 4, by a small margin.

## 2. Design

- Models: llama8 (Llama-3.1-8B-Instruct), mistral7, gemma9, as in the pilots. LoRA only above the steering layer L; hyper-parameters of pilots 8-10 (`results/p5_pilot9/hparams_<model>.json`): llama8 lr 3e-4, 6 epochs; mistral7 lr 1e-4, 4 epochs; gemma9 lr 2e-4, 4 epochs; all bs 8, gradient clip 1.0.
- Taught set: admiration, excitement, fear, disappointment, gratitude, optimism (pilot 8).
- Assignment at level phi: C(phi) = cos(phi) C_9b + sin(phi) C_8. C_9b and C_8 are orthogonal, so the Frobenius norm is 3.674 at every level.

  | level | phi | valence contrast (V, C, G) | alignment a |
  |---|---|---|---|
  | a100 | 0.0 | 1.25, -0.02, -1.34 | 1.000 |
  | a067 | 47.9 | 0.92, -0.06, -0.97 | 0.729 |
  | a033 | 70.7 | 0.52, -0.07, -0.53 | 0.406 |
  | a000 | 90.0 | 0.11, -0.06, -0.10 | 0.086 |

  a = ||sum_e v_e c_e|| / the same for C_9b, with v = NRC-VAD v1 valence centred over the 20 GoEmotions labels used in P4/P5. The a values in the table are the ones used in the analysis.
- Direction: forward C(phi) and reversed -C(phi).
- Control N: one per model and seed. Same texts, the role drawn from a random taught emotion over the pilot-8 slot vectors (config a100_f). It is shared by the 8 C runs of that model and seed. This is a known simplification: the role vectors of N match the C runs exactly only at a100 and a000.
- Seeds: 11, 12, 13 (new). Total 3 models x 3 seeds x (8 C + 1 N) = 81 runs.
- Measurement: theta on eF (20 emotions), sF (30 subreddit-topic directions) and iso (12 isotropic random directions), no grad, the P4 confirm_v7 directions and layer.

## 3. Measures

For each model m, seed s, condition (level, direction): D = theta_C - theta_N on attributes V, C, G (indices 0, 1, 3).

- Predictor for a direction u: pred(u) = sum_e K(u, e)+ D_e over the six taught emotions. K = cosine of the P4 confirm_v7 directions of model m; negative values set to 0.
- r_emo: Pearson correlation of D and pred over the 14 untaught emotions x 3 attributes (42 values).
- r_sF: the same over the 30 sF directions x 3 attributes (90 values).
- **Emotion excess X = atanh(r_emo) - atanh(r_sF)** (primary per-run quantity).
- Secondary per-run quantities: the slope difference (least squares through the origin, emotion minus sF); the rms of untaught-emotion D divided by the rms of iso D; the cross-seed correlation of untaught-emotion D within a condition.
- Reversal score V_rev: for attributes V and G, the correlation of centred valence v_u with D_u over the untaught emotions, multiplied by the sign of the forward (C(phi)) contrast on that attribute and, for reversed runs, by -1, averaged over V and G.
- Code: the quantities above are computed with the same code as `03_解析/linctl_v0/linctl_analyze.py` (md5 82dbbaf9198815e26ded5fb139e2b885), adapted only in the run names. The adapted script is committed before any main-experiment result is read (`p5/analysis/v3_analyze.py`).

## 4. Exclusion

- A C run is excluded if its final evaluation accuracy on the taught contexts (`acc_by_context` in the train_lora log) is below 0.90 on more than one of the six emotions. An N run is never excluded for accuracy.
- A run that fails (training or measurement) is not repeated with another seed. Failures and exclusions are reported with counts.
- If an N run fails, the 8 C runs of that model and seed are dropped from the primary test.

## 5. Primary test and decision rule

- Model: X = beta0_m + beta * a + u_{m,s} + e, with a random intercept for each model-seed (it absorbs the shared N). Forward and reversed runs both enter.
- Inference: a permutation test that shuffles the four level labels within each model x seed x direction block (10,000 permutations, seed 20270102). One-sided, alpha 0.05. Per-model slopes beta_m are reported with a bootstrap over seeds (10,000).
- **Supported**: beta > 0 with p < 0.05, AND beta_m > 0 in at least 2 of the 3 models.
- **Not supported**: otherwise. We then report that the valence-aligned versus non-aligned difference seen in the pilots does not grow with alignment at matched strength, and we do not claim that alignment decides generalization.
- Individual levels are not tested one by one as the primary test.

## 6. Secondary tests (reported whatever the primary outcome)

1. Reversal: at a100, V_rev > 0 for both forward and reversed runs, averaged over seeds, in at least 2 of 3 models (that is, the valence pattern of the untaught emotions flips with the assignment). The slope of V_rev on a, as in section 5.
2. Magnitude and reproducibility: the iso-normalised rms and the cross-seed correlation of untaught-emotion D, against a.
3. Predictability from before training: the correlation of D with the valence prediction v_u x (sum_e v_e c_e) and with the K_AI prediction from the assigned c. Reported, not used for the decision, because whether a taught role shows up in theta varies by seed (pilot 9b).
4. H3' (shared versus AI-specific structure): nested predictors, valence only -> NRC VAD -> K_AI with the valence component removed. Not judged (reported as "not decidable") in any condition where the cross-seed correlation of untaught-emotion D is below 0.2.
5. Taught-D size (added 2027-01-02 after pilot 10, before the main experiment starts): in pilot 10 (Mistral, seed 1) the rms of the taught-emotion D was about half as large at the two middle levels (0.31, 0.34) as at the ends (0.68, 0.81), although the assignment norm is the same. We therefore also fit the primary model with the run's taught-emotion rms D as a covariate, X = beta0_m + beta * a + gamma * rms_taught + u_{m,s} + e, with the same permutation test. This is reported next to the primary test and does not change the decision rule in section 5.

## 7. What this test cannot show

- That the same mechanism works in pre-training or post-training.
- That the emotion representations themselves were formed by learning (layers up to L are frozen).
- A conclusion about human emotion theory (dimensional versus categorical). It can show only which form of representation a model uses for generalizing a learned role, and under which condition.
- The pilot-7 taught set spread along valence whatever the assignment (pilot 9a). This test holds the taught set fixed, so it does not decide whether other sets behave the same way (planned as experiment 3, not preregistered here).
