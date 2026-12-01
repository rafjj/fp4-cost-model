"""Cooling curve of the GPU: how fast it cools after sweep-like load (decision D34).

Measures the idle baseline temperature, then for each heat duration: loads the GPU (bf16 GEMMs
with the L2 flush between them, as in a sweep block), then idles and logs NVML every 0.5 s
until the temperature is back within 2 C of the baseline or a cap is hit. The cooldown guard's
target and timeout come from this curve.

    python scripts/probe_cooling.py --out results/logs/cooling_curve.csv

Long (about 15 minutes): run it in tmux.
"""

import argparse
import csv
import time

import torch

from fp4cost.harness.device import Telemetry
from fp4cost.harness.timing import L2Flusher


def fan_pct(tel) -> int:
    try:
        return tel._nv.nvmlDeviceGetFanSpeed(tel._h)
    except Exception:
        return -1


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--heat-s", type=float, nargs="+", default=[20, 60, 120])
    p.add_argument("--baseline-s", type=float, default=30)
    p.add_argument("--cool-cap-s", type=float, default=300)
    p.add_argument("--dt", type=float, default=0.5)
    args = p.parse_args()

    tel = Telemetry()
    assert tel.ok, "NVML needed"
    flush = L2Flusher(torch.cuda.get_device_properties(0).L2_cache_size)
    a = torch.randn(8192, 8192, device="cuda", dtype=torch.bfloat16)
    b = torch.randn(8192, 8192, device="cuda", dtype=torch.bfloat16)
    c = torch.empty(8192, 8192, device="cuda", dtype=torch.bfloat16)
    torch.cuda.synchronize()

    fh = open(args.out, "w", newline="")
    w = csv.writer(fh)
    w.writerow(["run", "phase", "t_s", "temp_c", "sm_clock_mhz", "power_w", "pstate", "fan_pct", "throttle"])
    t_start = time.time()

    def log(run, phase, t0):
        s = tel.sample()
        w.writerow([run, phase, round(time.time() - t0, 2), s["temp_c"], s["sm_clock_mhz"],
                    round(s["power_w"], 1), s["pstate"], fan_pct(tel), s["throttle"]])
        fh.flush()
        return s

    def idle(run, phase, max_s, stop_at=None):
        t0 = time.time()
        while time.time() - t0 < max_s:
            s = log(run, phase, t0)
            if stop_at is not None and s["temp_c"] <= stop_at:
                return time.time() - t0, True
            time.sleep(args.dt)
        return time.time() - t0, False

    idle("baseline", "idle", args.baseline_s)
    fh.flush()
    temps = [int(r[3]) for r in csv.reader(open(args.out)) if r[0] == "baseline"]
    base = sorted(temps)[len(temps) // 2]
    print(f"baseline {base} C", flush=True)

    for heat in args.heat_s:
        run = f"heat{int(heat)}"
        t0 = last = time.time()
        while time.time() - t0 < heat:
            for _ in range(4):
                flush()
                torch.matmul(a, b, out=c)
            torch.cuda.synchronize()
            if time.time() - last >= args.dt:
                s = log(run, "load", t0)
                last = time.time()
        s = tel.sample()
        print(f"{run}: end of load {s['temp_c']} C, {s['sm_clock_mhz']} MHz, {s['power_w']:.0f} W", flush=True)
        took, ok = idle(run, "cool", args.cool_cap_s, stop_at=base + 2)
        print(f"{run}: back to {base + 2} C in {took:.1f} s" if ok else f"{run}: not back after {took:.0f} s",
              flush=True)
    print(f"total {time.time() - t_start:.0f} s", flush=True)


if __name__ == "__main__":
    main()
