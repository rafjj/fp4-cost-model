"""How many repetitions per config? Time each config many times, then see how stable the
estimates would have been with fewer.

    python scripts/reps_study.py                 # -> results/reps_study_raw.csv, results/reps_study.csv

For each shape, N_REPS samples per config are taken exactly as the sweep takes them (inputs
checked, warm-up, L2 flush, (config, rep) in random order, CUPTI). The median of all N_REPS
samples is the reference ("true") time. Each config's samples, in time order, are then cut into
consecutive chunks of R, as if the run had used R reps, and for each R:

  median_err   mean |chunk median - true| / true, over configs and chunks
  regret_mean  picking the fastest config from one chunk: true time of the pick / true best - 1,
  regret_max   averaged / worst over chunks (what noise costs the oracle and RQ2)
  optimism     how much faster the best chunk median looks than the true best (the bias the
               split-half noise guard removes), mean over chunks
"""

import argparse
import os
import random
import statistics
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pandas as pd  # noqa: E402
import torch  # noqa: E402

from fp4cost.backends import get_backend  # noqa: E402
from fp4cost.harness.device import Telemetry, device_info  # noqa: E402
from fp4cost.harness.sweep import SweepOptions, _setup_gemm, _setup_quant, _warm_up  # noqa: E402
from fp4cost.harness.timing import L2Flusher, time_samples  # noqa: E402
from fp4cost.reference import Recipe  # noqa: E402

SHAPES = [("quant", {"M": 128, "K": 4096}), ("quant", {"M": 512, "K": 4096}), ("quant", {"M": 4096, "K": 4096}),
          ("gemm", {"M": 128, "N": 4096, "K": 4096}), ("gemm", {"M": 2048, "N": 4096, "K": 4096})]
RS = [5, 10, 20, 30, 60]


def measure(family, shape, recipe, backend, dev, n_cfg, n_reps, seed):
    rng = random.Random(seed)
    setup = _setup_quant if family == "quant" else _setup_gemm
    run, check, meta, grid = setup(backend, family, shape, recipe, dev, 0)
    legal = []
    for cfg in rng.sample(backend.config_space(family, recipe), min(len(backend.config_space(family, recipe)), 3 * n_cfg)):
        try:
            run(cfg)
            if check(cfg)[0]:
                legal.append(cfg)
        except Exception:
            pass
        if len(legal) == n_cfg:
            break
    opts = SweepOptions()
    flusher = L2Flusher(dev.l2_bytes)
    tel = Telemetry()
    _warm_up(run, legal, flusher, tel, opts, dev.max_sm_clock_mhz)
    schedule = [c for c in legal for _ in range(n_reps)]
    rng.shuffle(schedule)
    clocks = []
    t0 = time.time()
    timed = time_samples([(lambda c=c: run(c)) for c in schedule], flusher,
                         after_each=lambda i: clocks.append(tel.sample()["sm_clock_mhz"]))
    wall = time.time() - t0
    rows, seen = [], {}
    for i, (c, t) in enumerate(zip(schedule, timed)):
        k = seen.get(c, 0)
        seen[c] = k + 1
        rows.append({"family": family, **{f"shape_{a}": v for a, v in shape.items()}, "config": c.key(),
                     "rep": k, "order": i, "kernel_us": t.kernel_us, "event_us": t.event_us,
                     "n_kernels": t.n_kernels, "sm_clock": clocks[i], "bytes": meta["bytes"],
                     "regime": meta["regime"]})
    return pd.DataFrame(rows), wall / len(schedule), len(backend.config_space(family, recipe))


def analyse(raw: pd.DataFrame) -> pd.DataFrame:
    out = []
    for key, g in raw.groupby(["family", "shape"], sort=False):
        by = {c: d.sort_values("rep")["kernel_us"].tolist() for c, d in g.groupby("config")}
        n = min(len(v) for v in by.values())
        true = {c: statistics.median(v) for c, v in by.items()}
        best = min(true.values())
        for r in RS:
            k = n // r
            errs, regrets, optim = [], [], []
            for j in range(k):
                med = {c: statistics.median(v[j * r:(j + 1) * r]) for c, v in by.items()}
                errs += [abs(med[c] - true[c]) / true[c] for c in by]
                pick = min(med, key=med.get)
                regrets.append(true[pick] / best - 1)
                optim.append(1 - min(med.values()) / best)
            out.append({"family": key[0], "shape": key[1], "regime": g["regime"].iloc[0], "configs": len(by),
                        "true_best_us": round(best, 2), "true_spread": round(max(true.values()) / best, 2),
                        "R": r, "chunks": k, "median_err": statistics.mean(errs),
                        "regret_mean": statistics.mean(regrets), "regret_max": max(regrets),
                        "optimism": statistics.mean(optim)})
    return pd.DataFrame(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--configs", type=int, default=16)
    ap.add_argument("--reps", type=int, default=120)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    backend, dev = get_backend("triton"), device_info()
    recipe = Recipe("mxfp4", "rn", 0, "ocp")
    frames, cost = [], []
    for family, shape in SHAPES:
        t = time.time()
        raw, per_sample, space = measure(family, shape, recipe, backend, dev, args.configs, args.reps, args.seed)
        name = "x".join(str(v) for v in shape.values())
        raw["shape"] = name
        frames.append(raw)
        cost.append({"family": family, "shape": name, "s_per_sample": per_sample, "space": space})
        print(f"{family} {name}: {raw['config'].nunique()} configs x {args.reps} reps, "
              f"clock {raw['sm_clock'].min()}-{raw['sm_clock'].max()} MHz, {time.time() - t:.0f}s", flush=True)
        torch.cuda.empty_cache()
    raw = pd.concat(frames, ignore_index=True)
    os.makedirs("results", exist_ok=True)
    raw.to_csv("results/reps_study_raw.csv", index=False)
    res = analyse(raw).merge(pd.DataFrame(cost), on=["family", "shape"])
    res["timing_s_full_space"] = res["s_per_sample"] * res["R"] * res["space"]
    res.to_csv("results/reps_study.csv", index=False)
    pd.set_option("display.width", 200)
    show = res.assign(median_err=lambda d: (100 * d.median_err).round(2),
                      regret_mean=lambda d: (100 * d.regret_mean).round(2),
                      regret_max=lambda d: (100 * d.regret_max).round(2),
                      optimism=lambda d: (100 * d.optimism).round(2),
                      timing_s_full_space=lambda d: d.timing_s_full_space.round(1))
    print("\n(percent; timing_s_full_space = timing seconds per shape over the whole config space at R reps)")
    print(show[["family", "shape", "regime", "true_best_us", "true_spread", "R", "chunks", "median_err",
                "regret_mean", "regret_max", "optimism", "timing_s_full_space"]].to_string(index=False))


if __name__ == "__main__":
    main()
