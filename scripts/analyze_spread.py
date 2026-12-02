"""Apply the gating rule to sweep results.

    python scripts/analyze_spread.py results/quant_*.csv results/gemm_*.csv

Prints, per (backend, family, recipe, shape set): the best static config, the
median and p90 speedup of the per-shape oracle over it (noise-guarded: chosen on
half the samples, scored on the other half; naive numbers alongside), and GATE
PASS/FAIL. Only the Llama shape set gates; probe shapes are a stress test. Also prints
the legality counts (the sm_120 legality map) and measurement noise, and
writes results/spread_summary.json.
"""

import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pandas as pd  # noqa: E402

from fp4cost.analysis import (  # noqa: E402
    GATE_MEDIAN, GATE_P90, GATE_SET, RQ2_K, RQ2_REGRET, RQ2_SHARE, RQ3_SHARE, RQ3_SLOWDOWN, RQ4_MAX_FRACTION,
    RQ4_REGRET, CLOCK_DROP, GATE_PIPELINE, layout_table, clock_table, legality_table, noise_table, rq3_detail, rq3_table, spread_table, regime_breakdown,
)


def main():
    paths = sys.argv[1:]
    if not paths:
        sys.exit(__doc__)
    df = pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)

    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 20)

    print("== Legality (status counts per family/recipe) ==")
    print(legality_table(df).to_string(index=False))

    print(f"\n== Clock rule: shapes throttled or > {CLOCK_DROP:.0%} below the reference clock ==")
    print(clock_table(df).to_string(index=False))

    print("\n== Measurement noise: relative IQR of each (shape, config) ==")
    print(noise_table(df).round(3).to_string(index=False))

    spread = spread_table(df)
    print(f"\n== Spread vs best static config  (gate: median >= {GATE_MEDIAN} or p90 >= {GATE_P90}) ==")
    cols = ["backend", "family", "recipe", "pipeline", "shape_set", "n_shapes", "n_configs", "static_config",
            "speedup_median", "speedup_p90", "speedup_max", "speedup_median_naive", "speedup_p90_naive",
            "gate_pass", "gate_decides", "note"]
    print(f"  (D45: per layout pipeline; the {GATE_PIPELINE} pipeline decides, the others are reported)")
    print(spread[cols].to_string(index=False))
    raw = spread_table(df, clock_rule=False)
    changed = (raw[["speedup_median", "speedup_p90", "gate_pass"]].reset_index(drop=True)
               .compare(spread[["speedup_median", "speedup_p90", "gate_pass"]].reset_index(drop=True))
               if len(raw) == len(spread) else None)
    if changed is None or not changed.empty:
        print("\n  Robustness check, without the clock rule (clock-invalid shapes kept):")
        print(raw[cols].to_string(index=False))
    else:
        print("  (same result without the clock rule)")

    lay = layout_table(df)
    if not lay.empty:
        print("\n== Layout pipelines: best swz vs best row per shape (descriptive, never part of a verdict: D45) ==")
        print(lay.groupby(["backend", "family", "recipe", "shape_set"])["swz_over_row"]
              .describe(percentiles=[0.1, 0.5, 0.9]).round(3).to_string())

    breakdown = regime_breakdown(df)
    if not breakdown.empty:
        print("\n== Breakdown by L2 regime (descriptive, never part of the verdict: D35) ==")
        print("  speedup_*: the gate group's static default on this regime's shapes; "
              "own_*: the regime's own static default")
        print(breakdown.to_string(index=False))

    print(f"\nSuccess criteria (fixed before data): RQ2 within {RQ2_REGRET:.0%} at k<={RQ2_K} on >={RQ2_SHARE:.0%} "
          f"of shapes; RQ3 >{RQ3_SLOWDOWN:.0%} slower on >={RQ3_SHARE:.0%} of legal shapes; "
          f"RQ4 within {RQ4_REGRET:.0%} with <={RQ4_MAX_FRACTION:.0%} of scratch measurements")
    rq3_rows = rq3_detail(df)
    rq3 = rq3_table(df, rq3_rows)
    if not rq3.empty:
        print("\n== RQ3: does the best config change with the recipe? ==")
        print(rq3.to_string(index=False))
        print("  (share_slower is over shapes where src's best config is legal under dst; illegal shapes are\n"
              "   share_illegal, a separate outcome; share_slower_fallback is for comparison only)")

    gating = spread[spread["gate_decides"]]
    passed = gating[gating["gate_pass"].astype(bool)]
    print("\nVerdict:")
    if passed.empty:
        print("  No family passes on any backend. Per the plan: write up the spread study + legality map, "
              "pivot to the vLLM PR.")
    else:
        keys = ["backend", "family"]
        passed_keys = set(map(tuple, passed[keys].values))
        for be, fam in sorted(passed_keys):
            groups = passed[(passed["backend"] == be) & (passed["family"] == fam)]
            print(f"  {be}/{fam}: PASS for {', '.join(groups['recipe'])} -> continue to RQ2-RQ4")
        for be, fam in sorted(set(map(tuple, gating[keys].values)) - passed_keys):
            print(f"  {be}/{fam}: FAIL -> report as a negative result")

    os.makedirs("results", exist_ok=True)
    with open("results/spread_summary.json", "w") as f:
        json.dump({"spread": spread.to_dict(orient="records"), "regime_breakdown": breakdown.to_dict(orient="records"),
                   "rq3": rq3.to_dict(orient="records")},
                  f, indent=2, default=str)
    rq3_rows.to_csv("results/rq3_detail.csv", index=False)
    print("\nwrote results/spread_summary.json and results/rq3_detail.csv")


if __name__ == "__main__":
    main()
