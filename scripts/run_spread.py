"""Week 5: the spread test (RQ1). Sweeps every legal config over the shape set.

    # quick smoke run (a few minutes): 3 shapes, 20 configs, 10 reps
    python scripts/run_spread.py --family quant --quick

    # the real thing, one family per process (a CUDA fault can poison the context)
    python scripts/run_spread.py --family quant     --recipes mxfp4-rn nvfp4-rn
    python scripts/run_spread.py --family had_quant --recipes mxfp4-rn-h32 nvfp4-rn-h16
    python scripts/run_spread.py --family gemm      --recipes mxfp4-rn nvfp4-rn

Kernels come from --backend (default triton).
Results are appended to results/<backend>_<family>_<gpu>.csv, and the run resumes where
it stopped if interrupted. Then: python scripts/analyze_spread.py results/*.csv
"""

import argparse
import json
import os
import re
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from fp4cost.analysis import GATE_SET, shape_set  # noqa: E402
from fp4cost.backends import BACKENDS, get_backend  # noqa: E402
from fp4cost.harness.device import device_info  # noqa: E402
from fp4cost.harness.sweep import SweepOptions, sweep  # noqa: E402
from fp4cost.reference import Recipe  # noqa: E402
from fp4cost.shapes import gemm_shapes, quant_shapes, quick_shapes  # noqa: E402


def parse_recipe(tag: str) -> Recipe:
    """'mxfp4-rn', 'nvfp4-sr-h16', 'mxfp4-rn-h32-ceil' -> Recipe."""
    parts = tag.split("-")
    fmt, rounding = parts[0], parts[1]
    had = next((int(p[1:]) for p in parts[2:] if re.fullmatch(r"h\d+", p)), 0)
    mx_scale = "ceil" if "ceil" in parts else "ocp"
    return Recipe(fmt, rounding, had, mx_scale)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backend", choices=sorted(BACKENDS), default="triton")
    ap.add_argument("--family", choices=["quant", "had_quant", "gemm"], required=True)
    ap.add_argument("--recipes", nargs="+", default=None)
    ap.add_argument("--reps", type=int, default=30)
    ap.add_argument("--l2", choices=["cold", "warm"], default="cold")
    ap.add_argument("--max-configs", type=int, default=None, help="random subset of the config space")
    ap.add_argument("--quick", action="store_true",
                    help="3 Llama shapes (smallest, median, largest), 20 configs, 10 reps")
    ap.add_argument("--out", default=None)
    ap.add_argument("--timer", choices=["cupti", "events"], default="cupti",
                    help="kernel timer: CUPTI kernel durations (default) or CUDA events (fallback)")
    ap.add_argument("--flush", choices=["clean", "dirty"], default="clean",
                    help="L2 flush in cold mode (D33): clean read pass (default) or the old dirty zero_()")
    ap.add_argument("--no-cooldown", action="store_true", help="skip the cooldown guard before each shape (D34)")
    ap.add_argument("--locked-clock", type=int, default=0, metavar="MHZ",
                    help="the clock set with nvidia-smi -lgc, if any: the clock rule's reference")
    args = ap.parse_args()

    defaults = {"quant": ["mxfp4-rn", "nvfp4-rn"], "had_quant": ["mxfp4-rn-h32", "nvfp4-rn-h16"],
                "gemm": ["mxfp4-rn", "nvfp4-rn"]}
    recipes = [parse_recipe(t) for t in (args.recipes or defaults[args.family])]
    if args.family == "had_quant":
        assert all(r.hadamard for r in recipes), "had_quant recipes need -h16 or -h32"

    backend = get_backend(args.backend)
    dev = device_info()
    if 0 < dev.power_limit_w < dev.default_power_limit_w - 1:
        print(f"WARNING: power limit {dev.power_limit_w:.0f} W is below the default {dev.default_power_limit_w:.0f} W "
              f"(set by the host?). Results are only comparable to runs at the same limit.")
    if args.locked_clock:
        print(f"NOTE: --locked-clock {args.locked_clock}: the protocol runs unlocked; use this for diagnostics only.")
    gpu = re.sub(r"[^a-z0-9]+", "_", dev.name.lower()).strip("_")
    out = args.out or f"results/{backend.name}_{args.family}_{gpu}{'_quick' if args.quick else ''}.csv"
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    with open(out.replace(".csv", "_device.json"), "w") as f:
        json.dump(dev.as_dict(), f, indent=2)

    opts = SweepOptions(reps=args.reps, l2=args.l2, max_configs=args.max_configs, timer=args.timer,
                        clock_locked_mhz=args.locked_clock, flush=args.flush, cooldown=not args.no_cooldown)
    shapes = gemm_shapes(dev.sm_count) if args.family == "gemm" else quant_shapes(dev.sm_count)
    if args.quick:
        shapes = quick_shapes(shapes)
        # the quick run must still reach the gate: spread_table decides it on the Llama set only
        assert any(shape_set(s["source"]) == GATE_SET for s in shapes), \
            "--quick shapes contain no Llama shape: the gate would not be exercised"
        opts.reps, opts.max_configs = 10, 20

    for r in recipes:
        configs = backend.config_space(args.family, r)
        print(f"\n== {backend.name} / {args.family} / {r.tag()}: {len(shapes)} shapes x {len(configs)} configs -> {out}")
        sweep(args.family, r, shapes, configs, dev, out, opts, backend=backend)


if __name__ == "__main__":
    main()
