#!/usr/bin/env python3
"""
final_decision_v3.py – §1 cross-model decision for H-V, CPU.
Confirmed only if Llama (confirmation) and OLMo (replication) both reach V_type (§5)
and D–V is distinguishable on Qwen (§6). Also checks that the three runs used the same
152 scenarios. Writes /root/aiemo/results/p4_naming_v3_final.json.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ.setdefault("P4V3_MODEL", "olmo")   # model_config needs a value; paths below are explicit
sys.path.insert(0, str(Path(__file__).parent))
from common import sha256_file
from v3_common import final_hv, write_json

R = Path("/root/aiemo/results")


def main() -> None:
    dirs = {m: R / f"p4_naming_v3_{m}" for m in ("qwen", "olmo", "llama")}
    qs = json.loads((dirs["qwen"] / "qwen_stage.json").read_text())
    dec = {m: json.loads((dirs[m] / "decision_v3.json").read_text())
           for m in ("olmo", "llama") if (dirs[m] / "decision_v3.json").exists()}
    shas = {m: sha256_file(dirs[m] / "scenarios_v3_152.json") for m in dirs
            if (dirs[m] / "scenarios_v3_152.json").exists()}
    if len(set(shas.values())) > 1:
        raise RuntimeError(f"scenario files differ across models: {shas}")
    out = {"H-V": final_hv(dec.get("olmo"), dec.get("llama"), qs["dv_distinguishable"]),
           "decisions": dec, "qwen_dv_distinguishable": qs["dv_distinguishable"],
           "qwen_rv_pair": qs["rv_pair"], "scenario_sha256": shas,
           "missing": [m for m in ("olmo", "llama") if m not in dec]}
    write_json(R / "p4_naming_v3_final.json", out)
    print(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
