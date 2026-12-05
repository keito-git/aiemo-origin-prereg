"""
extract_stimuli.py
==================
CPU-only: extract STIMULI dict from pilot1_2_v3.py via AST parsing
(no model loading, no GPU needed).
Writes stimuli_v3.json to the output path.
Invoked by launch_stage0.sh before stage0_prep.py.

Usage:
  python extract_stimuli.py --out /path/to/stimuli_v3.json
"""
from __future__ import annotations

import ast
import argparse
import json
from pathlib import Path

PILOT_SRC = Path("/root/aiemo/p4/pilot1_2_v3.py")


def extract_stimuli(src_path: Path) -> dict[str, list[tuple[str, str]]]:
    """
    Parse pilot1_2_v3.py and extract STIMULI dict without executing any code.
    STIMULI["X"] = [("hi", "lo"), ...] assignments are found by AST walk.
    """
    source = src_path.read_text(encoding="utf-8")
    tree = ast.parse(source)
    stimuli: dict[str, list[tuple[str, str]]] = {}

    for node in ast.walk(tree):
        if not isinstance(node, ast.Assign):
            continue
        if len(node.targets) != 1:
            continue
        tgt = node.targets[0]
        # Match:  STIMULI["X"] = [...]
        if not (isinstance(tgt, ast.Subscript)
                and isinstance(tgt.value, ast.Name)
                and tgt.value.id == "STIMULI"):
            continue
        key = ast.literal_eval(tgt.slice)
        val = ast.literal_eval(node.value)
        stimuli[key] = val

    if not stimuli:
        raise RuntimeError("No STIMULI assignments found in source file.")
    return stimuli


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract STIMULI from pilot1_2_v3.py")
    parser.add_argument("--src", default=str(PILOT_SRC),
                        help="Path to pilot1_2_v3.py")
    parser.add_argument("--out", required=True,
                        help="Output JSON path for STIMULI dict")
    args = parser.parse_args()

    src_path = Path(args.src)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"Parsing: {src_path}")
    stimuli = extract_stimuli(src_path)
    print(f"  Variables found: {sorted(stimuli.keys())}")
    for var, pairs in stimuli.items():
        print(f"  {var}: {len(pairs)} pairs")

    # Validate expected structure
    expected_vars = {"U", "S", "R", "V", "G", "A", "C", "Ag"}
    missing = expected_vars - set(stimuli.keys())
    if missing:
        raise RuntimeError(f"Missing expected variables: {missing}")

    total_pairs = sum(len(v) for v in stimuli.values())
    print(f"  Total pairs: {total_pairs}")

    # Save as JSON (list of lists, not list of tuples, for JSON compatibility)
    out_dict = {var: [list(pair) for pair in pairs]
                for var, pairs in stimuli.items()}
    out_path.write_text(json.dumps(out_dict, indent=2, ensure_ascii=False))
    print(f"Saved: {out_path}")
    print("extract_stimuli: OK")


if __name__ == "__main__":
    main()
