# OLMo indicator check v1 (2026-12-05, before any candidate or emotion steering on OLMo)

Prereg v2.5 §3.3 requires the same indicator checks on each confirmation model as on Qwen (medium baseline range, validity, r_SB ≥ .70 with 20 random directions × 10 splits, identifiability ≥ 9/10 per group) before steering with candidate or emotion directions. Failed indicators are dropped for that model.

Code = frozen v6 runner and analysis (`../indicators_v6_frozen/`, md5 a62d2874… and 04748c25…), chat format as in v6. Only these constants changed:
- model `allenai/OLMo-2-1124-7B-Instruct` @ 470b1fba1ae01581f270116362ee4aa1b97f4c84, hidden size 4096, layer 6 (unchanged);
- massive dims = [514] (rule, computed once in stage 0 on the chat direction stimuli);
- output paths.
Answer labels are digits; under the frozen rule (`Answer: {t}` last token) they are the single tokens "1"…"9" in OLMo, all distinct.

Why a separate script: stage 1 of `main_olmo_v1(_1)` re-implemented these checks incorrectly. Its r_SB steered with α = 0, so every difference was 0 and r_SB was NaN for all 15 indicators. Its identifiability step only reported baseline variance. That stage 1 output is not used for any decision. Validity there passed 15/15, but the decision uses this check.
