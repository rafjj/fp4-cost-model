"""The overnight GEMM sweep under a time budget (decision D41, the user's rule).

    # in tmux, at 23:00; the scope keeps this runner alive if the kernel kills one child (D44)
    systemd-run --user --scope -p OOMPolicy=continue \
        python scripts/run_gemm_budget.py > results/logs/gemm_budget_$(date +%F).log 2>&1

Rule:
  * the first recipe always runs;
  * before each next recipe: remaining = budget - elapsed since the start; run it only if
    remaining > margin x estimate(next recipe), otherwise stop (the rest waits for another night);
  * estimate(next) = max(projection from the D38 pilot, the measured time of the recipes already
    run, scaled by config count, and by shapes_total / shapes_timed for a recipe that resumed).
Each recipe runs as its own run_spread.py process (a CUDA fault can poison the context); a crashed
process is restarted, and the sweep resumes where it stopped (up to --retries restarts per recipe).
Every decision is printed with its numbers, and written to <out>_budget.json.
"""

import argparse
import json
import os
import subprocess
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

# D38 pilot, MXFP4, 1020 configs, 52 shapes: config-proportional minutes (timing 145 + checks 74
# + compile 12.5) and fixed minutes (cooldown + warm-up 21) per recipe.
PILOT_PER_CONFIG_MIN = (145 + 74 + 12.5) / 1020
PILOT_FIXED_MIN = 21.0


def projection_h(n_configs: int) -> float:
    return (PILOT_PER_CONFIG_MIN * n_configs + PILOT_FIXED_MIN) / 60


def decide(budget_h: float, elapsed_h: float, estimate_h: float, margin: float) -> tuple[bool, float]:
    """(run?, remaining hours). Run only if what is left exceeds margin x the estimate."""
    remaining = budget_h - elapsed_h
    return remaining > margin * estimate_h, remaining


def estimate_h(n_configs: int, done: list[dict]) -> float:
    """max(projection, measured hours per config of the recipes already run x n_configs).

    A recipe that resumed with some shapes already timed measured only part of its work:
    its hours are scaled up to the whole shape set (shapes_total / shapes_timed, D44)."""
    est = projection_h(n_configs)
    for d in done:
        if d["status"] == "done" and d["configs"] > 0:
            timed, total = d.get("shapes_timed", 0), d.get("shapes_total", 0)
            full = d["hours"] * (total / timed if timed > 0 and total > 0 else 1.0)
            est = max(est, full / d["configs"] * n_configs)
    return est


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--recipes", nargs="+", default=["mxfp4-rn", "nvfp4-rn"])
    ap.add_argument("--budget-h", type=float, default=21.0)
    ap.add_argument("--margin", type=float, default=1.2)
    ap.add_argument("--retries", type=int, default=3)
    ap.add_argument("--out", default=None, help="CSV (default: run_spread's results/triton_gemm_<gpu>.csv)")
    ap.add_argument("--dry-run", action="store_true", help="print the plan and estimates, run nothing")
    args = ap.parse_args()

    from fp4cost.backends import get_backend
    from fp4cost.harness.device import device_info
    from fp4cost.harness.sweep import remaining_shapes
    from fp4cost.shapes import gemm_shapes
    from run_spread import default_out, parse_recipe

    be = get_backend("triton")
    n_cfg = {t: len(be.config_space("gemm", parse_recipe(t))) for t in args.recipes}
    dev = device_info()
    shapes = gemm_shapes(dev.sm_count)
    csv_out = args.out or default_out(be.name, "gemm", dev)
    t0 = time.time()
    done = []
    log_path = (args.out or "results/triton_gemm").removesuffix(".csv") + "_budget.json"
    print(f"budget {args.budget_h} h, margin {args.margin}, recipes {args.recipes}, configs {n_cfg}", flush=True)

    for i, tag in enumerate(args.recipes):
        elapsed = (time.time() - t0) / 3600
        est = estimate_h(n_cfg[tag], done)
        if i == 0:
            go, remaining = True, args.budget_h - elapsed
            why = "first recipe always runs"
        else:
            go, remaining = decide(args.budget_h, elapsed, est, args.margin)
            why = (f"remaining {remaining:.2f} h {'>' if go else '<='} {args.margin} x estimate {est:.2f} h "
                   f"= {args.margin * est:.2f} h")
        print(f"[{time.strftime('%F %T')}] {tag}: {'RUN' if go else 'STOP'} ({why}); elapsed {elapsed:.2f} h",
              flush=True)
        rec = {"recipe": tag, "configs": n_cfg[tag], "estimate_h": round(est, 2), "elapsed_before_h": round(elapsed, 2),
               "remaining_h": round(remaining, 2), "decision": "run" if go else "stop", "why": why}
        if not go:
            rec["status"] = "not_run"
            done.append(rec)
            break
        if args.dry_run:
            rec["status"] = "dry_run"
            done.append(rec)
            continue
        cmd = [sys.executable, os.path.join(os.path.dirname(__file__), "run_spread.py"), "--family", "gemm",
               "--recipes", tag] + (["--out", args.out] if args.out else [])
        rec["shapes_total"] = len(shapes)
        rec["shapes_timed"] = remaining_shapes(csv_out, be, "gemm", parse_recipe(tag).tag(), shapes)
        ts = time.time()
        rc = None
        for attempt in range(args.retries + 1):
            print(f"[{time.strftime('%F %T')}] {tag}: start (attempt {attempt + 1}): {' '.join(cmd)}", flush=True)
            rc = subprocess.call(cmd)
            print(f"[{time.strftime('%F %T')}] {tag}: exit {rc}", flush=True)
            if rc == 0:
                break
        rec["hours"] = round((time.time() - ts) / 3600, 3)
        rec["status"] = "done" if rc == 0 else f"failed rc={rc}"
        done.append(rec)
        with open(log_path, "w") as f:
            json.dump({"budget_h": args.budget_h, "margin": args.margin, "recipes": done}, f, indent=2)
        if rc != 0:
            print(f"{tag}: failed after {args.retries + 1} attempts; stopping", flush=True)
            break
    with open(log_path, "w") as f:
        json.dump({"budget_h": args.budget_h, "margin": args.margin, "recipes": done,
                   "total_h": round((time.time() - t0) / 3600, 3)}, f, indent=2)
    print(f"[{time.strftime('%F %T')}] finished; total {(time.time() - t0) / 3600:.2f} h; see {log_path}", flush=True)


if __name__ == "__main__":
    main()
