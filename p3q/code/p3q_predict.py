"""P3 second-model replication v5.1: p3k_v4_predict.py unchanged, except that candidates missing from the frozen file
(H_VA_sun_matched when sun-matched failed, design v5.1 §3) are dropped from NAMED / HUMAN before running."""
import sys
from pathlib import Path

import numpy as np

import p3k_v4_predict as base

if __name__ == "__main__":
    if "--frozen" in sys.argv:
        keys = set(np.load(Path(sys.argv[sys.argv.index("--frozen") + 1]) / "frozen_v4.npz").files)
        missing = [nm for nm in base.NAMED if f"U_{nm}" not in keys]
        assert "H_VA_sun" not in missing and "F" not in missing and "H_mag" not in missing, missing
        base.HUMAN = tuple(h for h in base.HUMAN if h not in missing)
        base.NAMED = tuple(n for n in base.NAMED if n not in missing)
        print("dropped candidates:", missing, flush=True)
    base.main()
