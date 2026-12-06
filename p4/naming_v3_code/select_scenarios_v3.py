#!/usr/bin/env python3
"""
select_scenarios_v3.py – §3 scenario selection, CPU.

From the 240 v2 medium scenarios, exclude the 60 used by the v2 bidirectional check
(bidi_scenario_ids.json of the v2 OLMo run; the v2 draw is model-independent and is
re-derived here as a check), then draw 19 per candidate with seed 20261206 (152).
Writes OUT_DIR/scenarios_v3_152.json and the marker scenarios_v3_DONE.json.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from model_config import OUT_DIR
from common import load_scenarios, sample_bidi_scenarios, sha256_file, write_done_marker
from v3_common import select_scenarios_v3, V2_BIDI_IDS, SCEN_SEED, N_PER_CAND, write_json


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    scen = load_scenarios()
    v2 = json.loads(V2_BIDI_IDS.read_text())
    ids = v2["ids"]
    rederived = [{"cand": s["cand"], "idx": s["idx"]} for s in sample_bidi_scenarios(scen)]
    if rederived != [{"cand": d["cand"], "idx": int(d["idx"])} for d in ids]:
        raise RuntimeError("v2 bidirectional scenario ids differ from the re-derived draw")
    sel = select_scenarios_v3(scen["medium"], ids)
    counts = {c: sum(s["cand"] == c for s in sel) for c in sorted(scen["medium"])}
    assert all(v == N_PER_CAND for v in counts.values()) and len(sel) == 152, counts
    write_json(OUT_DIR / "scenarios_v3_152.json", {
        "seed": SCEN_SEED, "n_per_candidate": N_PER_CAND, "n": len(sel),
        "excluded_v2_bidi_ids_sha256": sha256_file(V2_BIDI_IDS), "counts": counts,
        "scenarios": sel,
    })
    write_done_marker(OUT_DIR, "scenarios_v3",
                      {"scenarios_v3_152.json": sha256_file(OUT_DIR / "scenarios_v3_152.json")})
    print(f"[scenarios] 152 selected: {counts}")


if __name__ == "__main__":
    main()
