"""Apply the gating rule to sweep results.

    python scripts/analyze_spread.py results/quant_*.csv results/gemm_*.csv

Prints, per (family, recipe, L2 regime): the best static config, the median and
p90 speedup of the per-shape oracle over it, and GATE PASS/FAIL. Also prints
the legality counts (the sm_120 legality map) and measurement noise, and
writes results/spread_summary.json.
"""

import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pandas as pd  # noqa: E402

from fp4cost.analysis import GATE_MEDIAN, GATE_P90, legality_table, noise_table, spread_table  # noqa: E402


def main():
    paths = sys.argv[1:]
    if not paths:
        sys.exit(__doc__)
    df = pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)

    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 20)

    print("== Legality (status counts per family/recipe) ==")
    print(legality_table(df).to_string(index=False))

    print("\n== Measurement noise: relative IQR of each (shape, config) ==")
    print(noise_table(df).round(3).to_string(index=False))

    spread = spread_table(df)
    print(f"\n== Spread vs best static config  (gate: median >= {GATE_MEDIAN} or p90 >= {GATE_P90}) ==")
    cols = ["family", "recipe", "regime", "n_shapes", "n_configs", "static_config",
            "speedup_median", "speedup_p90", "speedup_max", "gate_pass", "note"]
    print(spread[cols].to_string(index=False))

    passed = spread[spread["gate_pass"]]
    print("\nVerdict:")
    if passed.empty:
        print("  No family passes. Per the plan: write up the spread study + legality map, pivot to the vLLM PR.")
    else:
        for fam in sorted(passed["family"].unique()):
            groups = passed[passed["family"] == fam]
            print(f"  {fam}: PASS in {len(groups)} group(s) -> continue to RQ2-RQ4")
        for fam in sorted(set(spread["family"]) - set(passed["family"])):
            print(f"  {fam}: FAIL -> report as a negative result")

    os.makedirs("results", exist_ok=True)
    with open("results/spread_summary.json", "w") as f:
        json.dump(spread.to_dict(orient="records"), f, indent=2, default=str)
    print("\nwrote results/spread_summary.json")


if __name__ == "__main__":
    main()
