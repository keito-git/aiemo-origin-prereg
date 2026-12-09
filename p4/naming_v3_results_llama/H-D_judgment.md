# H-D の判定（prereg v3 §11、§12-2 の手順。2026-12-09 に手で記入）

入力：`p4/naming_v3_results_llama/naming_v3.json`（sha256 は analyze_v3_DONE.json と一致を確認）

| 条件 | 規則 | Llama の値 | 結果 |
|---|---|---|---|
| 1 | `raw.name == "D_type"` | `mixed_A_D`（最上位 V r=.948、関門 2 不合格：V 対 D p=.435、V 対 G p=.284） | 不通過 |
| 2 | `residual.name == "D_type"` | `V_type`（V r=.819、関門 1〜3 通過、V 対 D p=.0006） | 不通過 |
| 3 | `bidirectional.D.pass` | 152.5 対 95 パーセンタイル 25.5 | 通過 |

**判定：H-D は確定しない（条件 1・2 で不通過）。**

H-V（`p4/p4_naming_v3_final.json`）：Llama は not_V_type（条件 1 の生の署名で不通過。条件 2〜4 は通過）、OLMo も not_V_type → **H-V は確証されない。**

公開の時点についての記録：§12（ac92342）と v2 §6.6 の補足（d0525b4）は、Llama の v3 の判定の出力（2026-12-09 10:30 UTC）より前の 2026-12-09 02:56 UTC にコミットした。push は判定の出力のあとになった。§12 は判定の規則を変えていない。
