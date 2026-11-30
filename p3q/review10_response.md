# 外部査読10 受領と対応：Qwen での再現の設計案 v5（2026-11-30）

依頼：`32_第二モデル再現設計案_Qwen_v5_20261130.md` §7。判定：**小修正して事前登録**。原文は PI から貼り付けで受け取った。

| # | 指摘 | 対応（v5.1 = `34_…`） |
|---|---|---|
| 1 | 層の選び方はこのままでよい。論文に "the layer was selected without observing any task gradients or steering effects" と書く | 採る（§3 に明記） |
| 2 | C1 は REPLICATED の必須条件から外す。ランダムの x の範囲が狭いと、原理が成り立っていても有意にならない。C2 を原理の主の検定にし、C1 は確証の副次（範囲の中での用量反応） | 採る（§5.2） |
| 3 | C2 の統計量：Δ_fit = 当てはまりをそろえた群の平均 y − ランダムの平均 y。新しい課題を V/N 層別でブートストラップし、95% 区間の下限 > 0。「ランダムの 95% 点を超える」は強い効果の基準として併記 | 採る（§5.2） |
| 4 | C3（F のパーセンタイルが 5〜95）は同等性の検定ではない。"F was not exceptional among fit-matched subspaces" までにする。C2 と C3 の組み合わせで「予測の力は勾配を捉える性質にあり、F の同一性にはない」 | 採る（§5.2、§5.4） |
| 5 | C1 は、できれば課題とランダムな部分空間の二重ブートストラップ | 採る（§5.2） |
| 6 | 写像 1・2 だけでよい。論文では「写像を変えても変わらないことは Llama でだけ確かめ、Qwen では確かめていない」と区別する | 採る（§3） |
| 7 | 結論を弱める。原理が通らない場合：*The predictive advantage of task-derived functional structure replicated, but the proposed gradient-capture account was not independently confirmed in Qwen.* 主の再現が通らない場合：*The Llama result did not replicate in Qwen2.5-7B-Instruct under the matched protocol.*（"model-specific" は Discussion で可能性として） | 採る（§5.4） |
| 8 | τ の較正は省いてよい。ただし判定には使わない測定の診断（偶数・奇数場面の信頼性、効果の広がり、錨の推定の条件数）を結果と一緒に報告 | 採る（§5.3） |
| 9 | dirPC2 の比較は必ず残す（F > dirPC2 なら、方向の並びを超えた機能の情報を勾配から得ていると再確認できる） | 採る（§5.3 の確証の副次に上げる） |
| 10 | Qwen で 7 つ（主 3 条件、保留、Δ_fit、F は特別でない、F > dirPC2）がそろえば、主張は "Across two model families, …" になる | 記録 |
