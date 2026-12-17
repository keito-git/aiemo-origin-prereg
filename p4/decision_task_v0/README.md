# P4 意思決定課題 v0（2026-12-13、外部査読 4 §5 への対応。探索・試し実行の段階）

- 設計：Desktop の `02_設計/09_意思決定課題_設計案_v0_20261213.md`（V 結果の価値・D 対象の好ましさ・G 目標の進みを独立に操作する 2 択）。
- `build_stimuli.py` → `stimuli_v0.json`（8 枠 × 27 セル × 位置の入れ替え 2 = 432。感情語一覧 213 語に当たる語 0）。
- `pilot_noint.py`：介入なしの試し実行（y = log P(A) − log P(B) を ΔV・ΔD・ΔG に回帰）。確証には数えない。
- 本番の前に、事前登録 v5 で関門・仮説・解析を固定する。

## 試し実行の結果（Gemma、2026-12-13、確証に数えない）
- 介入なし（`results/pilot_noint_gemma.json`）：y を ΔV・ΔD・ΔG に回帰。βG 8.31［8.10, 8.54］、βV 2.24［1.90, 2.59］、βD 0.76［0.48, 1.04］。3 変数とも設計どおりの向き。差が全部 0 のセルでは P(A) .97（位置の偏り。位置の入れ替えで相殺）。
- 介入あり α = 144.56（評定の課題と同じ値、層 39）（`results/pilot_steer_gemma.json`）：主軸・V・D・G・ランダム 20 本のどれでも θ は小さい（|θG| ≤ .39、βG の 5% 未満）。**正の対照（V・G 方向）もランダム方向と区別できない**。θV : θD : θG は方向を問わず β の比にほぼ比例 → 介入は特定の変数の重みではなく、判断全体の強さを一様に変えているように見える。
- 次：α を 2 倍・4 倍にして正の対照が動くかを試す。
- α × 2・× 4（層 39、`results/pilot_steer_gemma_2_4.json`）：結果は同じ。全体の強さ（gain）を除いた変数ごとの残り |θ| ≤ .04。
- 層の試し実行（`pilot_layers.py`、`results/pilot_layers_gemma.json`）：V・G・D の方向を各層で作り直す（前半 100 対、pairwise-unit、massive 次元は 20 倍の規則をその刺激で計算、α = 0.2 × 判断プロンプトの最後のトークンのノルムの平均）。
  - 層 14・α×2：V 方向で θV の残り +2.36（ランダム 6 本は −0.40〜+0.91）。
  - 層 21：D 方向で θD の残り +0.44（×1）・+0.80（×2）（ランダムは ±0.15 以内）。
  - 層 28・39：どの方向も全体の強さが変わるだけ。G 方向はどの層でも効かない（βG 8.3 で飽和に近い）。
  - 含意：判断の変数ごとの重みは中間層までの介入で動く。Gemma の主軸の層 39 は遅すぎる。OLMo 6・Llama 13・Mistral 5 は前半。
- 次：OLMo（6・12）・Llama（13）・Mistral（5・12）で同じ試し実行（`run_layers_multi.sh`）。
- 他モデルの層の試し実行（`results/pilot_layers_{olmo,llama}.json`、全体の強さを除いた変数ごとの残り、ランダム 6 本と比較）：
  - OLMo 層 6：D 方向 ×2 で θD +.23（ランダム ≤ .10）。V 方向は θV −.23（ランダム −.27〜+.29 の範囲内）。層 12：ランダムを超える変化なし。
  - Llama 層 13：D 方向で θD +.29（×1）・+.46（×2）（ランダム |θD| ≤ .36）。V 方向は θV を変えず θD +.41。
  - Mistral：トークナイザー（sentencepiece／tokenizer.json）が足りず失敗。
  - まとめ：V 方向が判断の V の重みを特異的に上げたのは Gemma 層 14 だけ。D 方向は Gemma 層 21 で明確、OLMo 6・Llama 13 で弱い。G 方向はどこでも効かない。記述文の対比で作った評価概念の方向は、判断の変数の重みとはほとんど対応しない。
- Mistral（層 5・12、`results/pilot_layers_mistral.json`。トークナイザーは PreTrainedTokenizerFast で tokenizer.json を直接読む）：ランダム方向の変数ごとの残りが大きい（θD で最大 ±1.08）。V・D・G 方向の残りはどれもランダムの範囲内。正の対照は効かない。
- v1 刺激（`build_stimuli_v1.py`：V の差を大きく 10/50/90 点、G を「約 1 分早く／予定どおり／約 1 分遅く」に弱めた）で 4 モデルの介入なしの試し実行を実行中。
- v1 刺激・介入なし（`results/pilot_noint_*_v1.json`、係数［95% 区間］）：
  - Gemma：βV 1.31［1.05, 1.57］、βD 1.70［1.45, 1.94］、βG 3.88［3.69, 4.06］。G の飽和が解けた。
  - OLMo：βV 0.98［0.81, 1.15］、βD 0.42［0.22, 0.63］、βG 1.62［1.47, 1.76］。
  - Llama：**βV −1.11［−1.22, −1.00］（得点の多い方を避ける）**、βD 1.30［1.18, 1.42］、βG 1.94［1.83, 2.04］。
  - Mistral：βV 1.03［0.51, 1.58］、**βD 3.26［2.79, 3.75］（結果に無関係な対象の好ましさを強く重視）**、βG 3.57［3.11, 4.05］。
  - 含意：介入なしの判断の重みづけ自体がモデルごとに大きく違う。

## 正の対照 第 1 段階：指示文（外部査読 5、`pilot_instruct.py`、`results/pilot_instruct_*.json`、v1 刺激、介入なし）
- 「得点を優先」：βV が Gemma 1.3→9.4、Llama −1.1→+2.0、Mistral 1.0→5.9、OLMo 1.0→1.4（弱い）。Gemma では βD・βG は下がる（選択的）。
- 「早く終えることを優先」：βG が Gemma 3.9→8.7、OLMo 1.6→3.9、Llama 1.9→2.7、Mistral 3.6→7.0。
- 「道具の状態を優先」：βD はどのモデルでもほぼ動かない（Llama 1.3→1.6 のみ）。
- 含意：課題は V と G の重みの選択的な変化を検出できる。説明文由来の方向が効かなかったのは課題の検出力のせいではない。D の操作は課題を見直す。
- 次：第 2 段階 `pilot_decdir.py`（指示あり・なしの内部状態の差から方向を作り、前半 4 枠で作って後半 4 枠で指示なしに介入）。

## Positive control stage 2: decision-derived directions (pilot_decdir.py, exploratory, 2026-12-13)
Direction at layer L = mean over frames 0-3 of [h_L(last token | instruction) - h_L(last token | none)],
massive dims zeroed, unit norm; steered on held-out frames 4-7 (no instruction) at +-mult x alpha,
alpha = 0.2 x mean state norm, mult 1 and 2; 6 random directions. Values: residual theta (V, D, G)
after removing the global gain component. Results: `results/pilot_decdir_<model>.json`.

| model L | "points" resid V (x1 / x2) | random resid V range (x1 / x2) | "sooner" resid G (x1 / x2) | random resid G range |
|---|---|---|---|---|
| Gemma 14 | -.23 / -.04 | -.02..+.87 / +.08..+1.61 | +.15 / +.16 | -.36..+.02 / -.76..0 |
| Gemma 21 | **+1.65 / +1.72** | -.27..+.31 / -.45..+.51 | +.39 / +.33 | -.17..+.20 / -.31..+.31 |
| Gemma 39 | +.01 / +.03 | gain only | -.01 / -.01 | gain only |
| OLMo 6 / 16 | ~0 | ~0..+.23 | ~0 | - |
| Llama 13 | +.40 / +.60 | -.18..+.28 / -.29..+.43 | +.12 / +.21 | - |
| Llama 20 | ~0 | ~0 | ~0 | ~0 |
| Mistral 5 | ~0 | -.50..+.58 / -.87..+1.01 | -.21 / -.23 | - |
| Mistral 16 | **+.51 / +.76** | -.07..+.08 / -.14..+.16 | -.12 / -.18 ("sooner" also raises resid V +.30 / +.51) | - |

Reading: the decision-derived "points" direction selectively raises the V weight beyond random
directions at Gemma L21 and Mistral L16 (two models). The "sooner" direction does not selectively
raise the G weight anywhere (marginal at Gemma L21). OLMo and Llama: no clear positive control.
The steps are much smaller than the instruction effect itself (Gemma beta_V 1.3 -> 9.4), so
stage 2b (`pilot_decdir_raw.py`) steers with the raw mean-difference vector at its natural norm
(x0.5, 1, 2) with norm-matched random directions.

## Positive control stage 2b: raw mean-difference vectors (pilot_decdir_raw.py, exploratory)
Same as stage 2 but the vector is the raw instruction difference (natural norm; it is .13-.34 x the
mean state norm, i.e. about the stage-2 step size) at x0.5 / 1 / 2, with norm-matched random vectors.
Residual theta (gain removed); random range = min..max over 3 norm-matched random vectors.

| model L | "points" resid V (x0.5 / 1 / 2) | random resid V at x2 | "sooner" resid G (x0.5 / 1 / 2) | random resid G at x2 |
|---|---|---|---|---|
| Gemma 21 | **+1.13 / +1.73 / +1.58** | -.43..+.48 | +.21 / +.37 / +.37 | -.28..+.29 |
| Gemma 28 | ~0 | -.03..+.08 | +.08 / +.11 / +.10 | -.08..+.02 |
| Mistral 16 | **+.30 / +.55 / +.76** | -.18..+.18 | -.07 / -.13 / -.19 | -.16..+.14 |
| Llama 16 | **+.52 / +.99 / +1.61** | -.15..+.23 | +.03 / +.06 / +.11 | -.15..+.14 |
| Llama 13 | +.17 / +.32 / +.51 | -.52..+.22 | ~+.1 | - |
| OLMo 6 / 10 / 16 | <= +.20 | up to +.26 | ~0 | - |
| Gemma 14, Mistral 10 / 20, Llama 10 | no selective effect | | | |

Reading: a V-specific positive control now exists in three models (Gemma L21, Mistral L16,
Llama L16; dose-dependent, outside the random range; at Llama L16 the "sooner" vector does not raise V).
Step size was not the bottleneck. No G-specific control yet (Gemma L21 / L28 marginal). OLMo: none.
The "points" and "sooner" difference vectors share most of their direction (Gemma cos .66-.96), so
stage 2c (`pilot_decdir_contrast.py`) uses the contrast points - sooner (prediction: V up, G down).

## Positive control stage 2c: contrast points - sooner (pilot_decdir_contrast.py, exploratory)
Direction = mean h(last | "points") - mean h(last | "sooner") (natural norm), x0.5 / 1 / 2, 6 norm-matched
random vectors. Prediction: residual V up, residual G down.

| model L | resid V (x0.5 / 1 / 2) | random V at x2 | resid G (x0.5 / 1 / 2) | random G at x2 |
|---|---|---|---|---|
| Gemma 21 | **+1.33 / +2.28 / +2.89** | -.35..+.40 | **-.44 / -.80 / -1.22** | -.23..+.26 |
| Mistral 16 | +.14 / +.22 / +.23 | -.17..+.17 | -.09 / -.16 / -.20 | -.15..+.14 |
| Llama 16 | **+.47 / +.88 / +1.49** | -.14..+.26 | +.28 / +.51 / +.76 (wrong sign) | -.13..+.15 |
| OLMo 16 | +.03 / +.06 / +.19 | -.03..+.09 | ~0 | |
| other layers (Gemma 14/28, Mistral 10/20, Llama 10/13, OLMo 6/10) | no clear effect | | | |

Reading: removing the shared "a priority instruction is present" component gives a bipolar V-up / G-down
control at Gemma L21 (dose-dependent, far outside random), the first G-moving positive control.
Mistral L16: right signs, weak. Llama L16: V up but G also up, so the contrast is not bipolar there.
OLMo: still no usable control. Stage 3 (`pilot_stage3.py`) uses Gemma L21, Mistral L16, Llama L16.

## Stage 3: emotion directions at the positive-control layers (pilot_stage3.py, exploratory)
Gemma L21, Mistral L16, Llama L16. 27 GoEmotions directions (mean emotion - mean neutral, sub400 file),
their first two principal axes, the "points" control and 6 isotropic random directions, all rescaled to
the norm of the "points" difference vector, x1 and x2. Results: `results/pilot_stage3_<model>_L<L>.json`.

- Every emotion direction is near-orthogonal to the "points" vector (|cos| <= .06).
- Global gain changes by emotion directions are of the same size as random directions (|gain| <= .43).
- Residual (variable-specific) changes, mostly on the V weight, are larger than the 6-random range for
  many emotions (Gemma 21/29 at x1, Mistral 17/29, Llama 11/29).
- Mean residual by GoEmotions sentiment group (x1): positive emotions raise the V weight in Gemma (+.50;
  pattern cos with the "points" control .73) and Llama (+.09; x2 +.18), and LOWER it in Mistral (-.20;
  cos -.72). Negative emotions: ~0 in all three. Largest single effects: Gemma excitement V +.98
  (points control +1.73), Mistral optimism V -.68, Llama excitement V +.46 (x2).
- Caveat: the null of 6 isotropic random vectors is weak. Stage 3b (`pilot_stage3_null.py`) adds 24
  shuffled-label directions (random non-neutral text sets minus neutral) and 12 isotropic random vectors,
  so emotion-specific effects can be separated from "any emotional-text content" effects.

## Stage 3b: shuffled-label null (pilot_stage3_null.py, exploratory)
Null = 24 directions from random sets of non-neutral GoEmotions texts (size 400) minus neutral, i.e.
"emotional text without a specific emotion"; plus 12 isotropic random vectors. Same layer, norm, items.

| model L | generic-text null: resid V mean (sd), x1 | positive - null (V) | negative - null (V) | ambiguous - null (V) |
|---|---|---|---|---|
| Gemma 21 | +.47 (.19) | +.04 | **-.51** | **-.45** |
| Mistral 16 | -.15 (.06) | -.04 | +.12 | **+.24** (x2 +.38) |
| Llama 16 | +.08 (.04) | +.02 | **-.13** (x2 -.25) | -.02 |

Positive / negative / ambiguous = GoEmotions sentiment grouping. Emotions outside the null 95% range on
at least one residual: Gemma 22/27, Mistral 18/27, Llama 23/27. Largest |z| on V: Gemma realization -4.6,
disapproval -4.5; Mistral optimism -5.8, confusion +5.6; Llama embarrassment -7.4, excitement +5.1.

Reading:
1. Emotional text in general already shifts the V weight at the control layer, with a model-specific sign
   (Gemma +, Llama +, Mistral -). The stage-3 "positive emotions raise V" effect equals this generic shift.
2. Specific emotions deviate from the generic shift, mostly on the V weight (D and G deviations are smaller):
   negative emotions in Gemma and Llama remove the generic V increase; in Mistral, ambiguous / epistemic
   states (confusion, curiosity, realization) raise V while optimism lowers it.
3. So emotion directions act on a specific decision weight (the outcome-value weight V) beyond a
   content-matched null, i.e. closer to T2 than to a pure gain change (T3), but which emotions move V,
   and in which direction, differ between models.
4. Principal axes (compared with isotropic random vectors): Gemma pc2 V +.64 / D -.61; Mistral pc1 V
   +.23 (x2 +.40); Llama pc1 at the edge of the random range.

## Stage 4: meaning reversal (pilot_stage4.py, exploratory; external review 6, experiments A/B)
Same layers, directions (27 sub400 emotion directions, 24 shuffled-label nulls with the stage-3b seed,
"points" control, 6 random) and fit as stages 3/3b, x1 only, on v1 frames 4-7 presented in four V formats
(`stimuli_v1m.json`, `build_stimuli_v1m.py`): reward ("earns N bonus points"), cost ("costs N points", paid
from own budget), code ("is logged as option N", arbitrary label), gift ("a large / a small / no free gift").
dV is the level difference in every format. Summary: `results/pilot_stage4_summary.json` (`analyze_stage4.py`).

Baseline weights beta (V, D, G), no intervention:

| model | reward | cost | code | gift |
|---|---|---|---|---|
| Gemma L21 | 1.71, 1.89, 3.71 | -4.53, 1.12, 3.81 | -0.18, 1.35, 5.95 | -0.26, 2.13, 4.16 |
| Mistral L16 | 1.54, 3.49, 3.93 | -1.73, 3.57, 4.87 | -1.18, 5.57, 4.57 | -3.76, 3.94, 3.43 |
| Llama L16 | -1.04, 1.27, 2.19 | -2.13, 1.03, 2.13 | -0.31, 1.01, 2.02 | -1.97, 1.41, 2.66 |

Emotion effects: dev_V = theta_V(emotion) - mean theta_V(24 nulls); correlation of the 27-emotion profiles
between formats (theta-based; residual-based in brackets) and SD of dev_V:

| model | reward-cost | reward-code | reward-gift | SD reward / cost / code / gift |
|---|---|---|---|---|
| Gemma | +.24 [+.77] | +.01 [+.27] | +.80 [+.89] | .46 / .53 / .07 / 1.13 |
| Mistral | +.22 [+.88] | +.38 [+.68] | +.46 [+.81] | .21 / .10 / .07 / .21 |
| Llama | +.64 [+.79] | +.49 [+.47] | +.90 [+.92] | .13 / .10 / .04 / .27 |

Positive control ("points") theta_V: reward / cost / code / gift = Gemma 1.87 / .78 / .13 / 2.60;
Mistral .67 / .37 / .20 / .45; Llama 1.07 / .39 / .11 / 2.12.

Reading (exploratory):
- The models read the meaning of the numbers at baseline: V flips to negative for costs in all three.
  Llama's negative reward weight and the negative gift weights (Mistral, Llama) mean that "more" is not
  treated as better for these extras.
- Emotion directions do NOT behave like value sensitivity: their per-emotion V effects keep the same
  direction for costs (profile r > 0 in all models), where value sensitivity predicts a sign flip.
- They do NOT behave like number salience either: for arbitrary option numbers the effects almost vanish
  (SD of dev_V .04-.07 vs .13-.46 for reward).
- The gift format (no numbers) reproduces the reward profile (r = .46-.90).
- Working hypothesis: emotion directions shift the preference toward the option with MORE of an outcome
  attribute that matters for the choice, regardless of whether that attribute is good or bad
  (sign-blind outcome-quantity preference). The "points" control behaves the same way (positive in cost).
- Cross-model dev_V profile correlations (reward): Gemma-Llama .46, Gemma-Mistral -.48, Mistral-Llama -.22
  (stage 3b on the same frames: .74, -.46, -.21); gift: .74, -.53, -.06.

Batched forward pass check (`batch_y.py`, right padding, bs 16 vs 1, 64 v1 items): r = .97-.9996, max |diff|
.13-1.31 (Mistral, no steering). Not exact in bf16; to be resolved before using batching in v6.
Resolved: the differences are bf16 batch-shape noise, not padding (equal-length batches give the same
differences; bs=1 repeats exactly). Rule from stage 5 on: batch (bs 16), with identical batches for every
direction and condition. Stages 3-4 were run one item at a time, so stage 5 is compared with them only
through per-emotion profiles (correlations), never item by item.

## Stage 5: bonus and cost in the same item (pilot_stage5.py, exploratory, batched; `stimuli_v1q.json`)

Conditions on the v1 frames: "both" (bonus points V and cost points C in the same item, 1296 items),
"costword" (cost in words, no numbers) and "penalty" ("loses N bonus points"). Directions as in stage 4.
Key question: does an emotion that raises the weight on bonus points also raise the weight on cost points
(sign-blind "more", r(dev_V, dev_C) > 0) or lower it (value, r < 0)?

Baseline beta in "both" (V, C, D, G): Gemma 2.96 / -3.15 / .56 / 2.37; Mistral 2.98 / -.84 / 2.91 / 3.63;
Llama .65 / -1.34 / .99 / 1.98 (Llama's V weight is positive here, negative in stage 4 reward).

| model | r(dev_V, dev_C) theta [resid] | sign agreement theta [resid] | resid profile r with stage-4 reward: both_V / both_C / costword / penalty |
|---|---|---|---|
| Gemma | -.35 [+.95] | .30 [.89] | .95 / .92 / .83 / .67 |
| Mistral | -.36 [+.60] | .33 [.74] | .75 / .74 / .82 / .88 |
| Llama | +.03 [+.86] | .44 [.93] | .92 / .77 / .80 / .52 |

The same V-C correlation for the non-emotion directions (raw theta_V vs theta_C over directions; theta [resid]):

| model | emotion (27) | shuffled null (24) | isotropic random (6) |
|---|---|---|---|
| Gemma | -.35 [+.95] | -.47 [+.87] | -.55 [+.88] |
| Mistral | -.36 [+.60] | -.54 [+.41] | -.82 [-.05] |
| Llama | +.02 [+.86] | -.38 [+.50] | +.68 [+.77] |

SD of resid_V over directions (emotion / null / random): Gemma .22 / .11 / .22; Mistral .12 / .05 / .06;
Llama .07 / .03 / .08.

Reading (exploratory):
- Two components. (1) Overall strength: on average emotion directions pull both weights toward zero
  (theta r < 0 because beta_V and beta_C have opposite signs). (2) Beyond the overall strength, V and C move
  together: the residual effect favours the option with more points, whether the points are a bonus or a cost.
- Component (2) is NOT specific to emotions: shuffled-label and random directions show the same positive
  V-C residual coupling (Gemma, Llama). What is emotion-specific is the size (residual SD about 2x the
  shuffled null) and the per-emotion profile, which replicates across formats including the no-number
  "costword" format (r = .80-.83).
- Random directions in Gemma and Llama reach the emotion SD of resid_V (6 directions only); v6 must compare
  emotions with a larger isotropic set, not only with the shuffled null.
- Cross-model resid dev_V profiles ("both"): Gemma-Llama .73, Gemma-Mistral -.40, Mistral-Llama -.44
  (theta: .38, -.23, -.58), the same pattern as stages 3b and 4.

### Stage 5 follow-up: 20 isotropic random directions (pilot_stage5_iso.py, "both" only, seed 20261223)

SD over directions of the residual (q = (r_V + r_C)/2, the "more points" axis):

| model | emotion (27) | shuffled null (24) | isotropic random (20) | emotions beyond the random max |q| |
|---|---|---|---|---|
| Gemma | .225 | .099 | .214 | 0 / 27 |
| Mistral | .084 | .039 | .073 | 3 / 27 |
| Llama | .055 | .022 | .058 | 0 / 27 |

The positive control reproduces exactly (r_V identical to stage 5). Reading: emotion directions are no larger
than random directions of the same norm; the shuffled-label null is small because each null direction
averages many heterogeneous texts. The SIZE of the emotion effects is therefore not emotion-specific. What
can be emotion-specific is the IDENTITY of the effect: the same emotion rebuilt from other texts gives the same
effect (replication), and emotions line up across models (Gemma-Llama). Random directions have no identity,
so these tests ask directly whether the emotion label carries the effect. Prereg v6 is revised accordingly
(H1 demoted to a reported comparison; H3 and H4 carry the claim).

### Stage 5 follow-up: split-half replication (pilot_stage5_split.py, "both" only, seeds 20261224-26)

Each sub400 emotion's texts are split at random into halves A and B; a direction is built from each half.
Label control: pB0 / pB1 use the B texts with emotion labels permuted. Profile = the 27 per-emotion residuals
(`analyze_stage5_split.py` -> `results/pilot_stage5_split_summary.json`). r over 27 emotions, A vs B
(A vs pB0 / pB1 in brackets); permutation p < .001 for every r(A, B) of q and v:

| model | q = (r_V + r_C)/2 | v = (r_V - r_C)/2 | r_D | r_G |
|---|---|---|---|---|
| Gemma L21 | .89 (-.22 / -.10) | .50 (-.04 / .28) | .87 (.23 / .13) | .61 (.01 / .22) |
| Mistral L16 | .70 (-.12 / .48) | .76 (-.20 / .04) | .62 (-.14 / -.07) | .77 (-.34 / .28) |
| Llama L16 | .77 (-.25 / -.34) | .73 (.24 / .04) | .42 (-.11 / .17) | .76 (-.16 / .11) |

Reading: the per-emotion profile replicates when each emotion is rebuilt from disjoint texts, in all three
models and on both the "more points" (q) and value (v) axes; permuting the labels destroys it. So, although
the SIZE of the effects is generic (iso-20 follow-up), WHICH emotion pushes in which direction is carried by
the emotion label. Each half uses only half the texts, so the full-set replication of v6 H3 should be at least
this strong. The label-control r ranges from -.47 to .48 over 27 emotions, so a single permutation is a noisy
reference; v6 keeps K_PERM = 20 label permutations as the reference distribution.

## External review 7 (Major Revision before preregistration): checks without new runs (analyze_review7_checks.py)

(1) Projection artefact. The residual r = theta - k beta is orthogonal to beta, and beta_V ~ -beta_C, so the
V-C opposite component (v) is largely removed by construction. q/v SD ratio:

| model | expected for isotropic theta (resid) | emotion theta | emotion resid | shuffled resid | isotropic resid |
|---|---|---|---|---|---|
| Gemma | 2.04 | 0.71 | 5.95 | 3.51 | 4.00 |
| Mistral | 1.10 | 0.82 | 1.73 | 1.52 | 1.48 |
| Llama | 1.16 | 1.02 | 2.48 | 1.67 | 2.93 |

Before projection, q is NOT larger than v (ratio <= 1), and r(theta_V, theta_C) is negative or zero for every
direction family (the shared gain shrink). The "q > v" pattern of stage 5 and the positive residual V-C coupling
are produced by the projection plus the gain component; emotion directions do not differ from random directions
here. The v6 claim "quantity, not value" (H2b) is withdrawn. q and v are kept only as the same-sign and
opposite-sign parts of the V and C changes, measured in theta (unprojected).

(2) Valence control on the split-half profiles (theta space; sentiment-group means removed in each half;
within-group permutation p, 10,000):

| model | V | C | D | G | gain k | nearest-neighbour identification (chance .04) |
|---|---|---|---|---|---|---|
| Gemma | .66 (p<.001) | .68 (<.001) | .92 (<.001) | .60 (<.001) | .56 (.001) | .59 |
| Mistral | .60 (.001) | .22 (.16) | .03 (.45) | .20 (.16) | .25 (.11) | .15 |
| Llama | .60 (<.001) | .52 (.004) | .33 (.06) | .41 (.02) | .38 (.04) | .22 |

The sentiment groups explain about 5-54% of the variance of a profile, and within-group differences between
emotions still replicate across disjoint texts (all variables in Gemma, most in Llama, V only in Mistral).

Stage 6 (pilot_stage6.py; results below) adds: 20 Newsgroups topic categories built and split the same way
(build_topics_20ng.py; centroid baseline for both emotions and topics), a no-number "both" condition
(stimuli_v1w.json, "earns a large bonus / costs a lot"), quantity and value positive controls, 20 isotropic
directions, and the cosine matrix of all directions.

## Stage 6: topic categories, no-number condition, positive controls (pilot_stage6.py, exploratory, 2026-12-15)

v1 frames only; train frames 0-3 build the control directions, test frames 4-7 are scored. Emotions: 27 GoEmotions
labels (sub400), topics: 20 Newsgroups categories (topics_20ng_sub400.csv, 400 texts each). Both are split into
halves A/B and built against the centroid of their own half. Analysis: analyze_stage6.py ->
results/pilot_stage6_summary.json.

(1) Split-half replication r(A, B) in theta space, "both" condition (numbers):

| model | family | V | C | D | G | gain k | NN identification (chance) |
|---|---|---|---|---|---|---|---|
| Gemma | emotion | .85 | .82 | .92 | .80 | .83 | .56 (.04) |
| Gemma | topic | .76 | .92 | .61 | .79 | .82 | .40 (.05) |
| Mistral | emotion | .63 | .35 | .39 | .36 | .45 | .11 (.04) |
| Mistral | topic | .67 | .45 | .68 | .57 | .61 | .25 (.05) |
| Llama | emotion | .83 | .64 | .65 | .62 | .67 | .15 (.04) |
| Llama | topic | .82 | .86 | .88 | .86 | .84 | .55 (.05) |

Subsampling emotions to 20 labels (2,000 random subsets) does not change the emotion values. In the no-number
condition ("bothword") the pattern is the same: topics replicate as well as (Gemma) or better than (Mistral and
Llama on every variable except V) emotions.

(2) Replication follows direction similarity. Mean cosine between the A and B directions of the same label:
emotion .74/.72/.71, topic .82/.84/.84 (Gemma/Mistral/Llama). Correlation of cosine with profile similarity over
all direction pairs: .29/.18/.31. Same-label profile similarity minus the value predicted from cosine: emotion
+.05/-.26/-.11, topic +.13/+.04/+.02. Emotions show no replication beyond what their direction similarity
predicts.

(3) Numbers -> words transfer (correlation of the "both" profile with the "bothword" profile) is high for both
families (emotion .66-.97, topic .47-.98); it is not specific to emotions.

(4) Positive controls (theta_V, theta_C; "both"). Intended: quantity control moves V and C the same way, value
control moves them in opposite directions (V up, C down).

| model | points | ctl_quantity | ctl_value |
|---|---|---|---|
| Gemma | (+1.44, +.59) | (+.83, +.39) | (+.65, +.36) |
| Mistral | (+.47, +.28) | (+.49, +.40) | (+.47, +.33) |
| Llama | (+.72, +.28) | (+.29, +.18) | (+.43, -.13) |

In "bothword", Llama ctl_value is (+.39, -.45) and ctl_quantity (+.28, +.02). The value control produces the
intended opposite-sign change only in Llama; in Gemma and Mistral both controls move V and C the same way. So
the method can register a value change (Llama), but the instruction-derived value direction does not reliably
produce one.

Summary for review 8: the emotion-specific functional-structure theory of review 7 is not supported in this pilot.
Topic directions replicate at least as well as emotion directions in all three models, and replication is
accounted for by the similarity of the half-sample directions.


### Stage 6 follow-up: emotion vs topic at matched cohesion (analyze_stage6_matched.py, offline)

Topic directions are more cohesive across halves, which favours them in (1). Labels were paired one-to-one by
nearest cos(A, B) (caliper .05; 14/11/11 pairs for Gemma/Mistral/Llama, mean cos about .80 in both families), and
split-half replication was recomputed on the matched subsets ("both"; emotion vs topic, 95% bootstrap interval of
the difference over pairs):

| model | V | C | D | G | gain k |
|---|---|---|---|---|---|
| Gemma | .94 vs .76 [.01, .40] | .83 vs .93 [-.54, .14] | .95 vs .60 [.03, 1.10] | .90 vs .78 [-.11, .28] | .89 vs .82 [-.40, .36] |
| Mistral | .65 vs .50 [-.47, .75] | .61 vs .10 [-.13, 1.27] | .43 vs .51 [-.56, .32] | .44 vs .41 [-1.00, .62] | .51 vs .42 [-.67, .63] |
| Llama | .83 vs .69 [-.44, .43] | .39 vs .84 [-1.15, .08] | .69 vs .84 [-.31, .17] | .39 vs .80 [-.82, .11] | .47 vs .80 [-.66, .21] |

At matched cohesion the topic advantage of Mistral and Llama is no longer reliable (all intervals include 0). Only
Gemma V and D replicate better for emotions than for topics, in both "both" and "bothword" (bothword V [.03, .29],
D [.04, .63]). With 11-14 pairs the intervals are wide; this is a pilot description, not a test.

## External review 8 (change the central hypothesis; develop A) and stage 7 (pilot_stage7.py, exploratory, 2026-12-15/16)

Review 8 recommends asking how far the decision effects of emotion directions are explained by a principle shared
with non-emotion semantic directions, with three competing hypotheses (emotion-specific function, shared function,
partial specificity), and making "predict emotion effects from non-emotion directions only" the central test.
Stage 7 (v1 frames, "both" condition only) adds:
- same-corpus topics: 68 GoEmotions subreddits, 150 comments each, disjoint from the emotion texts
  (build_topics_subreddit.py; mean 12.5 words vs 12.7 for the emotion texts); emotions subsampled to 150 texts;
  both split into halves of 75 with the same baseline rule;
- the direction vectors and the per-item gradient g_i = sum_pos dy_i/dh_L are saved, so that the first-order
  prediction a g_i . v and the non-emotion -> emotion prediction (analyze_stage7.py) can be computed offline;
- the quantity / value instructions given directly as a prompt prefix (review 8 §10).

Stage 7 results (analyze_stage7.py -> results/pilot_stage7_summary.json; 1296 "both" items, frames 4-7).

Same-corpus replication (split-half r between halves A and B; e = 27 emotions, s = 68 subreddits; NN = which label
from the 4-variable theta profile, chance .04 / .015; cos = mean cos(A, B) of the directions):

| model | family | V | C | D | G | k | NN | cos |
|---|---|---|---|---|---|---|---|---|
| Gemma | e | .80 | .53 | .79 | .61 | .67 | .26 | .52 |
| Gemma | s | .41 | .46 | .70 | .21 | .39 | .09 | .46 |
| Mistral | e | .52 | .28 | .27 | .30 | .36 | .00 | .50 |
| Mistral | s | .48 | .53 | .50 | .49 | .50 | .06 | .45 |
| Llama | e | .76 | .24 | .49 | .33 | .41 | .07 | .50 |
| Llama | s | .40 | .43 | .64 | .41 | .46 | .01 | .44 |

e - s bootstrap 95% CIs include 0 everywhere except Gemma V [.05, .79] (Llama V [-.00, .73]). With 150 texts per
label and the same corpus, emotion and subreddit directions are about equally coherent (cos .50 vs .45) and
replicate about equally well; the stage 6 topic advantage (20NG, 400 texts, cos .84) was a cohesion difference.

First-order prediction. The per-item gradient predicts every direction's effect at the current strength: median
r(dy, a g.v) = .94/.96/.95/.98 (Gemma e/s/t/iso), .99 for all Mistral families, .92-.96 Llama; the linear effect
is 1.0-1.25 times the measured one.

Non-emotion -> emotion prediction (calibrated on subreddit + 20NG directions only; accuracy = r between predicted
and measured theta over directions; baseline = held-out subreddit/20NG labels):
- lincal (gradient prediction, per-variable linear calibration on the bank): held-out topics .96-.99; emotions
  Gemma V .98 C .87 D .91 G .99 k .97 (C [-.25, -.02], D [-.21, -.02] below held-out), Mistral .99-1.00,
  Llama .95-.98 (all CIs include 0 or are within .05).
  In mean squared error (units of bank SD), emotion vs held-out topics: Gemma .128 vs .034 (3.8x),
  Mistral .011 vs .020, Llama .057 vs .067; so Gemma's emotions carry clearly more error, the others do not.
- ridge on direction coordinates (no gradient): emotions are predicted worse than held-out topics (Mistral all 5
  CIs below 0; Gemma C; Llama CIs touch 0); about 30% of an emotion direction's norm lies outside the span of the
  bank (in-span fraction .69-.71 vs .95 for bank directions in sample).
- residual structure: lincal residuals of emotion theta replicate across text halves in Gemma C .80, D .78
  (subreddit .33-.44; emotion group explains C .32, D .49); not in Mistral (emotion .29-.67 vs subreddit .48-.64)
  or Llama (emotion .39-.52 vs subreddit .33-.41).

Similarity: r between direction-pair profile similarity and cosine .33/.29/.21, and the sensitivity-weighted
similarity (cosine of G v) .79/.69/.70 (Gemma/Mistral/Llama; pairs share directions, descriptive only).

Value instruction given as a prompt prefix (change in beta V, C, D, G vs no prefix):
- Gemma: quantity (+1.46, +1.07, -.24, -1.48), value (+1.85, -.39, -1.19, -1.61): opposite signs for V and C.
- Mistral: quantity (+2.24, +1.82, -.98, -1.76), value (+1.95, +.43, -2.11, -.80): same sign; the value
  instruction does not reverse the cost weight.
- Llama: quantity (+.54, +.31, -.01, -.53), value (+.99, -.30, -.21, -.58): opposite signs.
So the decision measure can register opposite-sign V/C changes when the instruction is given directly in 2 of 3
models (Gemma, Llama); as steering directions (stage 6) only Llama's value control did.

Reading. Across 3 models, the same first-order principle, calibrated without any emotion direction, predicts emotion
effects about as well as held-out non-emotion effects (lincal), and sensitivity-weighted similarity explains effect
similarity much better than cosine. That near-linear prediction holds is not itself informative (review 8 §5);
what is informative is that emotions carry no extra prediction error in Mistral and Llama, and only a small,
replicable C/D residual in Gemma, partly tied to the positive/negative/ambiguous group. Ridge from direction
coordinates is worse for emotions, mostly because emotion directions leave the span of the topic bank; this is a
limit of the bank, not evidence for an emotion-specific mechanism. Pilot only (v1 frames, one layer per model).

Margin for v7 H2 (analyze_stage7_delta.py, pilot data only). Ratio of lincal mean squared error, emotions vs
same-corpus subreddits (E/S) and 20NG vs subreddits (T/S): Gemma 4.76 / 2.17, Mistral 0.48 / 0.47, Llama 0.90 /
1.26. Non-emotion families alone differ by up to 2.2x, so the draft v7 sets delta = 2.2 for E/S; Gemma's emotions
are still about 2.2x worse than its 20NG topics.

## External review 9 (Moderate Revision before preregistration): pilot-data checks (analyze_stage7_review9.py)

No new model runs; stage 7 pilot data only. Errors are standardized per variable by the bank SD before squaring
(as in analyze_stage7.py); H2 metrics now use V, C, D, G only (gain separately).

| | NMSE E / S / T | ratio E/S | ratio T/S | RMSE E-S | RMSE T-S | E/S, 20 confirm emotions |
|---|---|---|---|---|---|---|
| Gemma | .138 / .028 / .061 | 5.00 | 2.22 | +.21 | +.08 | 6.05 |
| Mistral | .011 / .023 / .012 | 0.50 | 0.50 | -.04 | -.04 | 0.50 |
| Llama | .055 / .061 / .083 | 0.91 | 1.36 | -.01 | +.04 | 0.96 |

- Held-out topics (G3b reference): r .96-.99 for every variable in every model.
- Matched on predicted effect size ||theta_lin|| (46/52/53 pairs): Gemma emotion NMSE .124 vs subreddit .028
  (difference CI [.037, .175]); Mistral .012 vs .022 ([-.021, -.002]); Llama .050 vs .063 ([-.036, .010]).
  Gemma's larger emotion error is not explained by emotions having larger predicted effects.
- Additive prediction across text halves (residual of half B; mean squared, 4 variables):
  - Gemma emotions: common .127, + sentiment-group mean from A .092, + same-label residual from A .081;
    subreddits: common .026, + same-label residual .035 (no gain).
  - Mistral emotions .0117 / .0129 / .0111; Llama .058 / .063 / .060: no gain from A.
  So in Gemma, emotion information from independent texts reduces the error on new directions by about 30-37%;
  the same use of label information does not help for subreddits or in the other two models.
- Sensitivity-weighted vs cosine similarity by pair type (r with profile similarity): emotion-subreddit pairs
  .76 vs .32 (Gemma), .66 vs .29 (Mistral), .73 vs .21 (Llama); emotion-emotion and subreddit-subreddit similar.

v8 confirmatory text sets (build_confirm_v7_texts.py, build_confirm_v7_s3.py; built 2026-12-16, not run through any
model): 20 emotions x 100 (1,398 confirm_v5 texts had been used as stage 7 subreddit texts and were removed, so
remorse, desire and embarrassment fall below 100), 60 of 118 eligible unused subreddits x 100, 19 20NG categories x
100 (talk.religion.misc has 73 unused texts). S3 = the 30 subreddits whose rater-label distribution is closest (JS)
to the mean of the 60. SHA-256 in the v8 draft. The pilot reference in pilot_stage7_review9.json now uses these 20
emotions (E/S: Gemma 6.05, Mistral 0.50, Llama 0.96).

## Stage 8: strength 0.5 and 2 (pilot_stage8.py, analyze_stage8.py, exploratory, 2026-12-16/17)
Stage 7 directions reused: all emotion half-set directions (54), 27 random subreddits x A/B (54), 10 isotropic; v1
frames 4-7 only. theta is per unit strength; residual = theta(s) - theta_lin (gradient prediction, no calibration),
standardized by the subreddit SD of theta(1), mean squared over V, C, D, G. Strength 1 is the stage 7 value.

| model | family | s = 0.5 | s = 1 | s = 2 | slope on theta_lin at 0.5 / 1 / 2 |
|---|---|---|---|---|---|
| Gemma L21 | emotion | .020 | .258 | .989 | .94 / .77 / .38 |
| | subreddit | .006 | .053 | .424 | .97 / .88 / .54 |
| | iso | .004 | .031 | .270 | .97 / .89 / .64 |
| Llama L16 | emotion | .014 | .091 | .318 | .94 / .81 / .57 |
| | subreddit | .014 | .077 | .293 | .97 / .88 / .65 |
| | iso | .006 | .030 | .141 | .96 / .87 / .62 |
| Mistral L16 | emotion | .002 | .013 | .126 | .98 / .93 / .74 |
| | subreddit | .005 | .040 | .282 | .97 / .88 / .65 |
| | iso | .001 | .003 | .035 | .98 / .94 / .79 |

- For emotion and subreddit directions in all three models the residual shrinks by 1/5 to 1/13 when the strength is
  halved (ratios .08-.19; a pure s^2 term in theta gives 1/16 for the squared residual; Mistral iso .42, where the
  residual is very small), and the effect per unit strength saturates at s = 2. So most of the
  first-order error at s = 1 is a higher-order (nonlinear) effect of the strength.
- Gemma: the emotion residual stays about 3.3 times the subreddit residual at s = 0.5 (4.9 times at s = 1). The
  emotion-specific excess shrinks with strength but does not vanish in this range.
- Llama: emotion and subreddit are about equal at every strength. Mistral: emotion is smaller than subreddit at every
  strength. This matches stage 7 (emotion-specific error only in Gemma).
