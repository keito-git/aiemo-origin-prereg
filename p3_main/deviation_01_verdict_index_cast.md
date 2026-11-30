# 逸脱 01（2026-11-30）：判定のコードの型の不具合の修正

- 起きたこと：段階 B の操舵（38 課題すべて）が終わったあと、`p3k_v4_predict.py --phase final` が `IndexError` で止まった。判定の結果は何も出力されておらず、修正の時点で、予測と実測の照合はまだ一度も計算していない。
- 原因：方向の集合の保留の対象 `targets_hold` は `frozen_v4.npz` の A1/A2（numpy の整数）から作られ、`predictions_v4.json` に書き出すときに `default=float` で小数（例 1.0）になった。判定でその小数を添字に使ったため止まった。selftest は予測を JSON に書き出さずに判定に渡していたので、この経路を通らなかった。
- 修正：判定で読み込んだ方向の番号を整数に戻す（`targets_main` と `targets_hold`、2 か所）。selftest に JSON の往復を加えた（修正後も SELFTEST_OK）。差分は 4 行の追加と 2 行の削除。
- 変えていないもの：予測の値（`predictions_v4.json`、ハッシュ `4e859a99…` は同じ）、検定、閾値、判定の規則、課題、操舵の結果。
- 登録時のコード：`code/p3k_v4_predict.py` の登録時の版は commit 6fdc0aa にある。
