"""
stage4_promotion.py – Stage 4: "X の軸" promotion test (Llama-3.1). STUB.
==========================================================================
Prerequisites: stage3_DONE.json present and verified.

This stage is a stub. Implementation pending PI review of Stage 3 results.
§7 promotion criteria:
  1. Induction: steering context with X high/low → axis projection changes
     (> 95th pctile of random direction projections)
  2. Necessity: removing axis → ≥30% drop in X-effect on X-indicator;
     drop > 95th pctile of same-norm random direction removals

Only axes named "X_type" (not "RV_type") are candidates for promotion.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from common import RESULTS_DIR, check_done_marker, write_done_marker, sha256_file

OUT_DIR = RESULTS_DIR


def main() -> None:
    import json
    from datetime import datetime, timezone

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # Verify stage3 DONE
    check_done_marker(OUT_DIR, "stage3", [
        "naming_results.json",
        "sig_axis_b.npy",
    ])

    print("Stage 4 (promotion) is a stub.")
    print("Implementation requires PI review of Stage 3 naming results.")
    print("To be implemented after Stage 3 results are reviewed.")
    print("\n§7 criteria to implement:")
    print("  1. Induction: steer with high/low-X context → axis projection change")
    print("     Threshold: > 95th pctile of 1000 random direction projections")
    print("  2. Necessity: remove axis → ≥30% drop in X effect on X-indicator")
    print("     AND drop > 95th pctile of same-norm random direction removals")
    print("  3. Applies only to axes named 'X_type' (not 'RV_type')")
    print("  4. 'Named representative 1–2 axes' constraint (§7)")

    stub_path = OUT_DIR / "stage4_stub.json"
    stub_path.write_text(json.dumps({
        "status": "stub",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "note": "Stage 4 not yet implemented. PI review of Stage 3 required.",
        "todo": [
            "Implement §7 induction: steer with high/low-X context prompts",
            "Implement §7 necessity: measure X-effect drop with/without axis",
            "Compare to 95th pctile of random direction baseline",
        ],
    }, indent=2))
    write_done_marker(OUT_DIR, "stage4", {
        "stage4_stub.json": sha256_file(stub_path)
    })
    print("\nStage 4 stub marker written.")


if __name__ == "__main__":
    main()
