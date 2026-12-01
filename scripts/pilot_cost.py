"""D38 protocol pilot: is the full GEMM sweep affordable (D36), and do long blocks drift (D34)?

    python scripts/pilot_cost.py run          # ~15-30 min: run in tmux, log to results/logs/
    python scripts/pilot_cost.py summarize    # read the pilot files, apply the D38 rules

Two shapes at the extremes, MXFP4, the full config space (1020, both EVICT values), 30 reps:
  1. o_proj M = 1 (smallest Llama shape): compile, the fixed per-sample overhead (flush, launch,
     sync, NVML) and kernel attribution with tightly packed few-us kernels.
  2. gate_up M = 8192 (largest): the ~10 min block, thermal and power-limit drift.
Shapes run as separate sweep calls in this order, with an empty Triton cache, so the kernels each
shape compiles are counted (does M = 1 compile separately from M % 16 == 0?).

This is a protocol pilot, not data collection: only wall-clock, clocks, temperatures and
attribution are read. No speedup, spread or gate number is computed or printed, and the files go
to results/pilot/, outside the results/*.csv the analysis reads.
"""

import argparse
import glob
import json
import os
import sys
import time

OUT_DIR = CACHE_DIR = CSV = TRACE_DIR = CACHE_JSON = ""


def _paths(out_dir):
    global OUT_DIR, CACHE_DIR, CSV, TRACE_DIR, CACHE_JSON
    OUT_DIR = out_dir
    CACHE_DIR = os.path.join(OUT_DIR, "triton_cache")
    CSV = os.path.join(OUT_DIR, "pilot_d38.csv")
    TRACE_DIR = os.path.join(OUT_DIR, "trace")
    CACHE_JSON = os.path.join(OUT_DIR, "compile_counts.json")

# ---- D38 rules, fixed before the run -------------------------------------------------------
D36_TIMING_MIN = 40.0     # D36 estimate: timing per recipe at 1020 configs (24 Llama shapes)
D36_COMPILE_MIN = 48.0    # D36 basis: quantizer smoke run, ~56 s for 20 configs -> 2.8 s/config x 1020
REVISIT_FACTOR = 3.0      # D36 revisit rule
DRIFT_LIMIT = 0.02        # D34: chunk if the block's clock falls > 2% from its first to last 10%
KERNEL = "_block_scaled_gemm_kernel"


def _gemm_kernel_entries() -> int:
    return len(glob.glob(os.path.join(CACHE_DIR, "*", f"{KERNEL}.json")))


def run(max_configs=None, reps=30):
    if os.path.exists(CSV):
        sys.exit(f"{CSV} exists: the pilot runs once on an empty cache. Move it away to rerun.")
    os.makedirs(CACHE_DIR, exist_ok=True)
    if os.listdir(CACHE_DIR):
        sys.exit(f"{CACHE_DIR} is not empty: the compile measurement needs a cold cache.")
    os.environ["TRITON_CACHE_DIR"] = os.path.abspath(CACHE_DIR)  # before triton is imported

    sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
    from fp4cost.backends import get_backend
    from fp4cost.harness.device import device_info
    from fp4cost.harness.sweep import SweepOptions, sweep
    from fp4cost.reference import Recipe
    from fp4cost.shapes import gemm_shapes, quick_shapes

    be, dev = get_backend("triton"), device_info()
    recipe = Recipe("mxfp4", "rn", 0, "ocp")
    q = quick_shapes(gemm_shapes(dev.sm_count))
    shapes = [q[0], q[-1]]
    assert (shapes[0]["M"], shapes[0]["N"]) == (1, 4096) and (shapes[1]["M"], shapes[1]["N"]) == (8192, 28672)
    configs = be.config_space("gemm", recipe)
    if max_configs:  # smoke test of this script only
        configs = configs[::max(1, len(configs) // max_configs)][:max_configs]
    print(f"pilot: {len(configs)} configs, shapes {[(s['M'], s['N'], s['K']) for s in shapes]}, {reps} reps")
    opts = SweepOptions(reps=reps, trace_dir=TRACE_DIR)
    counts = {}
    for s in shapes:
        before, t0 = _gemm_kernel_entries(), time.time()
        sweep("gemm", recipe, [s], configs, dev, CSV, opts, backend=be)
        counts[f"{s['M']}x{s['N']}x{s['K']}"] = {"new_entries": _gemm_kernel_entries() - before,
                                                 "wall_s": round(time.time() - t0, 1)}
        print(counts)
    with open(CACHE_JSON, "w") as f:
        json.dump({"configs": len(configs), "per_shape": counts}, f, indent=2)


def summarize():
    import numpy as np
    import pandas as pd

    sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
    from fp4cost.analysis import THROTTLE_BAD, THROTTLE_BAD_MASK
    from fp4cost.harness.device import device_info
    from fp4cost.kernels.gemm import gemm_bytes_moved, gemm_flops
    from fp4cost.shapes import gemm_shapes

    df = pd.read_csv(CSV)
    cc = json.load(open(CACHE_JSON)) if os.path.exists(CACHE_JSON) else {}
    out = {"shapes": {}}
    per = {}
    for (m, n, k), g in df.groupby(["shape_M", "shape_N", "shape_K"]):
        key = f"{m}x{n}x{k}"
        first = g[g["attempt"] == 1]
        r = first.iloc[0]
        ok = first[first["status"] == "ok"]
        n_samples = int(ok["n"].sum())
        k_mean = float(ok["median_us"].mean())          # every config gets the same reps
        trace = pd.read_csv(os.path.join(TRACE_DIR, f"mxfp4-rn-ocp_{m}x{n}x{k}_a1.csv"))
        bad_bits = int(np.bitwise_or.reduce(trace["throttle"].clip(lower=0).astype(int) & THROTTLE_BAD_MASK))
        drift = 1 - r["block_clock_last"] / r["block_clock_first"] if r["block_clock_first"] > 0 else float("nan")
        d = {"legal": len(ok), "configs": len(first), "samples": n_samples,
             "pass1_first_s": r["pass1_first_s"], "pass1_rest_s": r["pass1_rest_s"],
             "compile_s_est": r["pass1_first_s"] - r["pass1_rest_s"] / max(r["check_seeds"] - 1, 1),
             "warmup_s": r["warmup_s"], "cooldown_s": r["cooldown_s"],
             "timing_loop_s": r["timing_loop_s"], "attrib_s": r["attrib_s"],
             "kernel_mean_us": k_mean,
             "overhead_per_sample_us": r["timing_loop_s"] * 1e6 / n_samples - k_mean,
             "attrib_per_sample_us": r["attrib_s"] * 1e6 / n_samples,
             "check_per_config_input_s": r["pass1_rest_s"] / max(r["check_seeds"] - 1, 1) / max(len(ok), 1),
             "samples_not_one_kernel": int((trace["n_kernels"] != 1).sum()),
             "clock_first": r["block_clock_first"], "clock_last": r["block_clock_last"], "drift": drift,
             "throttle_bad": [nm for nm, b in THROTTLE_BAD.items() if bad_bits & b],
             "temp_max": int(trace["temp_c"].max()), "power_med": float(trace["power_w"].median()),
             "retimed": bool((g["attempt"] == 2).any()),
             "flops": gemm_flops(m, n, k), "bytes": gemm_bytes_moved(m, n, k, 32), "M": m}
        per[key] = d
        out["shapes"][key] = {kk: (round(v, 4) if isinstance(v, float) else v) for kk, v in d.items()}
    out["compile_counts"] = cc

    # ---- projection to one recipe of the full GEMM sweep (all gemm_shapes), crude by design:
    # kernel time = max(flops / F, bytes / B), F from gate_up M = 8192, B from o_proj M = 1;
    # per-sample overhead and attribution from the M = 1 block; checks interpolated in kernel time.
    small = min(per.values(), key=lambda d: d["flops"])
    big = max(per.values(), key=lambda d: d["flops"])
    F, B = big["flops"] / big["kernel_mean_us"], small["bytes"] / small["kernel_mean_us"]
    kt = lambda s: max(gemm_flops(s["M"], s["N"], s["K"]) / F, gemm_bytes_moved(s["M"], s["N"], s["K"], 32) / B)  # noqa: E731
    o = small["overhead_per_sample_us"] + small["attrib_per_sample_us"]

    def check_s(k):
        x = np.clip((k - small["kernel_mean_us"]) / (big["kernel_mean_us"] - small["kernel_mean_us"]), 0, 1)
        return small["check_per_config_input_s"] + x * (big["check_per_config_input_s"] - small["check_per_config_input_s"])

    shapes = gemm_shapes(device_info().sm_count)
    n_cfg = big["configs"]
    reps = int(big["samples"] / max(big["legal"], 1))
    timing = sum(n_cfg * reps * (o + kt(s)) for s in shapes) / 60e6
    checks = sum(n_cfg * 9 * check_s(kt(s)) for s in shapes) / 60
    guards = len(shapes) * np.mean([d["warmup_s"] + d["cooldown_s"] for d in per.values()]) / 60
    classes = {("1" if s["M"] == 1 else "16" if s["M"] % 16 == 0 else "other") for s in shapes}
    split = all(v["new_entries"] > 0.5 * cc.get("configs", 1) for v in cc.get("per_shape", {}).values())
    per_class = np.mean([d["compile_s_est"] for d in per.values()]) / 60
    compile_min = per_class * (len(classes) if split else 1)
    out["projection_min_per_recipe"] = {
        "timing": round(timing, 1), "checks": round(checks, 1), "compile": round(compile_min, 1),
        "guards": round(guards, 1), "total": round(timing + checks + compile_min + guards, 1),
        "n_shapes": len(shapes), "specialization_classes": sorted(classes), "m1_compiles_separately": split}

    # ---- D38 rules
    bigd = big
    chunk = (bigd["drift"] > DRIFT_LIMIT) or bool(set(bigd["throttle_bad"]) - {"sw_power_cap"})
    out["rules"] = {
        "chunking_needed": bool(chunk),
        "sw_power_cap_seen": "sw_power_cap" in bigd["throttle_bad"],
        "timing_over_3x": bool(timing > REVISIT_FACTOR * D36_TIMING_MIN),
        "compile_over_3x": bool(compile_min > REVISIT_FACTOR * D36_COMPILE_MIN),
        "attribution_ok": all(d["samples_not_one_kernel"] == 0 for d in per.values()),
    }
    print(json.dumps(out, indent=2, default=str))
    with open(os.path.join(OUT_DIR, "pilot_d38_summary.json"), "w") as f:
        json.dump(out, f, indent=2, default=str)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["run", "summarize"])
    ap.add_argument("--dir", default="results/pilot")
    ap.add_argument("--smoke", action="store_true", help="8 configs, 3 reps: tests this script, measures nothing")
    a = ap.parse_args()
    _paths(a.dir)
    if a.cmd == "run":
        run(*((8, 3) if a.smoke else ()))
    else:
        summarize()
