# P3 第二のモデルでの再現 事前登録 v5.1（2026-11-30）：Qwen2.5-7B-Instruct

- 設計の本文：`00_研究計画/34_第二モデル再現設計_Qwen_v5.1_20261130.md`（このリポジトリでは `p3q/design_v5.1.md`）。**判定の規則はすべて設計の本文にある**。この文書は、その要約と登録の時点の記録である。
- 根拠：外部査読9（Llama v4.1 の結果と事後の解析）、外部査読10（判定「小修正して事前登録」、`p3q/review10_response.md`）。
- Llama の結果：`P3-main_preregistration_v4.1.md`、`p3_main/`（判定 PASS_TASK_AND_DIRECTION_HOLDOUT、commit 6c681cf）。事後の解析は `p3_main/posthoc/`（commit 234b816）。**この登録の原理の検定（C2・C1・C3・F > dirPC2）は、Llama では事後の解析として見つけたものを、Qwen で初めて確証として検定する。**

## 1. 登録の時点で Qwen について行ったこと

- モデルの取得（`Qwen/Qwen2.5-7B-Instruct`、リビジョン `a09a35458c702b33eeacc393d103063234e8bc28`）。
- トークナイザだけを使った、ラベルのトークンの確認（重みは使わない）：写像 1・2 のラベルと予備のラベルは、"\nAnswer:" のあとの " k" で、最後の 1 トークンだけが違う。数字は " " と数字の 2 トークンで、最後の数字だけが違う。Llama と同じ形。
- **Qwen の重みに、どの課題の文も、方向を作るための文も、まだ一度も入れていない。** 層も方向も F も、まだない。

## 2. 新しいコードと、その確認

- `run_p3q_prep.sh`、`build_dirs_p3q.sh`：Llama の `run_p3k_prep.sh`・`build_dirs_p3k.sh` から、モデル、出力の場所（`/root/aiemo/results/p3q/`）、層の範囲（1〜28、候補は [2, 26]）、sun-matched が通らない場合の扱い（欠測、止めない）、A の数の確認（36 でなければ止める）だけを変えた。
- `queue_p3q_train.sh`：v3.3 の 48 課題の資格試験 → smoke → 写像 1・2 の勾配 → 訓練の範囲の関門（22 以上、V・N 8 以上）→ `p3k_v4_freeze.py`（変更なし、同じ乱数種）→ `frozen_q/`。ここで止まり、凍結のハッシュを公開してから段階 A に進む。
- `queue_p3q_phaseA.sh`・`queue_p3q_phaseB.sh`：Llama の段階 A・B のキューから、モデル、層、方向、act_stats、凍結の場所、出力の場所だけを変えた。段階 B のあとに原理の検定を実行する。
- `p3q_predict.py`：`p3k_v4_predict.py` をそのまま使い、凍結のファイルにない候補（H_VA_sun_matched が欠測の場合）だけを外す。H_VA_sun・F・H_mag が欠ければ止まる。
- `p3q_principle.py`：原理の検定（設計 §5.2・§5.3）。
  - 確認：Llama のデータ（すでに公開した結果）で実行し、事後の解析の値を再現した（C3 の F のパーセンタイル 72、F − dirPC2 = .351）。Llama では C2（Δ_fit 1.03 [.91, 1.13]）、C1（Spearman .37 [.30, .42]）、F > dirPC2 がすべて通る。
  - 方向について効果をシャッフルした帰無のデータでは、C2・C1・F > dirPC2 はすべて通らない（Δ_fit −.02 [−.06, .01]、Spearman −.04 [−.14, .08]）。
  - Llama の値は、Qwen の判定には使わない（コードの確認のためだけ）。

## 3. 判定（設計 §5）

- 主の再現：v4.1 と同じ規則（F > H_VA_sun、F > H_mag、F > ランダム、課題 × 方向の集合の保留）。PASS_TASK_AND_DIRECTION_HOLDOUT ／ PASS_TASK_HOLDOUT ／ FAIL_<…>。
- 原理：C2（Δ_fit の 95% 区間の下限 > 0）が通れば REPLICATED、通らなければ NOT_CONFIRMED。
- 確証の副次：C1（ランダムの中の Spearman、二重ブートストラップ）、F > dirPC2。
- 記述：C3（当てはまりをそろえた群の中での F のパーセンタイル）、強い効果の基準、測定の診断。
- 結果ごとの結論の文：設計 §5.4。

## 4. 範囲の関門と止まる条件

- 層の健全性（全層で最大の r_V ≥ .90）が通らない：SUN_REPRO_FAILED。報告して止める。
- A の数が 36 でない：A_SET_SIZE_FAILED。報告して止める。
- 訓練の範囲（22 以上、V・N 8 以上）が通らない：NOT_DECIDED_TRAINING_COVERAGE。
- 検証の範囲（20 以上、V・N 10 以上、各領域 2 以上）が通らない：NOT_DECIDED_TASK_COVERAGE。
- smoke の有限差分の確認が通らない：SMOKE_CHECK_FAILED。報告して止める。

## 5. ハッシュ

`p3q/sha256.txt` に全ファイルのハッシュがある。凍結（`frozen_q/`）と予測（`predictions_v4.sha256`）のハッシュは、それぞれ作った時点で、次の段階の前に公開する。
