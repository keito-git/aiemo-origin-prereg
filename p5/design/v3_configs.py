# P5 plan v3 main experiment: write the 8 assignment configs (4 alignment levels x forward / reversed).
# C(phi) = cos(phi) C_9b + sin(phi) C_8 on the pilot-8 taught set; C_9b and C_8 are orthogonal, so the Frobenius norm
# is 3.674 at every level and only the valence alignment changes (03_解析/v3_design_v0/mix_levels.py).
# phi = arccos(1, 0.67, 0.33, 0) -> 0, 47.9, 70.7, 90 deg. Reversed = -C(phi). Cues as in 9b (condition Q not used).
# Usage: python design/v3_configs.py   (run from p5/)
import json
from pathlib import Path
import numpy as np
TD = Path("train_data")
c9 = json.loads((TD / "config_pilot9b.json").read_text()); c8 = json.loads((TD / "config_h3_pilot8.json").read_text())
assert c9["taught"] == c8["taught"]
LEVELS = {"a100": 1.0, "a067": 0.67, "a033": 0.33, "a000": 0.0}
for tag, t in LEVELS.items():
    phi = float(np.arccos(t))
    for d, s in (("f", 1.0), ("r", -1.0)):
        A = {e: (s * (np.cos(phi) * np.array(c9["assign"][e]) + np.sin(phi) * np.array(c8["assign"][e]))).round(6).tolist()
             for e in c9["taught"]}
        for k in c9["cues"]: A[k] = c9["assign"][k]
        M = np.array([A[e] for e in c9["taught"]]); assert abs(M.sum(0)).max() < 1e-9
        cfg = {"taught": c9["taught"], "cues": c9["cues"], "assign": A,
               "note": f"plan v3 main experiment: level {tag} (phi = {np.degrees(phi):.1f} deg), {'forward' if s > 0 else 'reversed'}; "
                       f"cos(phi) C_9b + sin(phi) C_8, Frobenius norm {np.linalg.norm(M):.3f}. Cues as in 9b."}
        (TD / f"config_v3_{tag}_{d}.json").write_text(json.dumps(cfg, indent=1))
        print(tag, d, round(float(np.linalg.norm(M)), 3))
