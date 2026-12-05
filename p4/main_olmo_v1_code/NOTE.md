# OLMo main-run code, frozen before stage 0 (2026-12-05)
- Chat format (prereg v2.5). Direction encoding reads the token covering the stimulus sentence's last character, located by offset mapping. In OLMo-2 this token is merged with the template newline (e.g. '.\n', '?\n') and is the last token of the templated sequence (checked on 3 examples; positions agree with batched right-padded tokenization).
- Stage order: 0 (directions, gates) -> 1 (indicator check, random directions only) -> 2 (group A signatures, axis extraction; stops). Stage 3 runs only after the axis sha256 is pushed here.
- CPU unit tests: 40/40 passed.
