"""Day-to-day reproducibility (decision D43): a small fixed panel, re-timed on different nights.

    # once, after the full sweeps (GEMM overnight run, quantizer sweep):
    python scripts/repro_panel.py build results/triton_gemm_<gpu>.csv results/triton_quant_<gpu>.csv
    # on 2-3 other nights, at different hours (~15 min each; not on a night the GEMM sweep runs):
    python scripts/repro_panel.py run
    # after the repeats:
    python scripts/repro_panel.py compare

The panel rule, the comparison and the verdict are in fp4cost/repro.py. Each repeat goes through
the sweep itself (checks, cooldown, warm-up, clock rule, 30 reps) into results/repro/run_<time>.csv.
The original sweep is run 0.
"""

import argparse
import re
import glob
import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))

DIR = "results/repro"
PANEL = os.path.join(DIR, "panel.json")


def _set_dir(d):
    global DIR, PANEL
    DIR, PANEL = d, os.path.join(d, "panel.json")


def build(csvs):
    import pandas as pd
    from fp4cost.harness.device import device_info
    from fp4cost.repro import build_panel, save_panel
    from fp4cost.shapes import gemm_shapes, quant_shapes
    if os.path.exists(PANEL):
        sys.exit(f"{PANEL} exists: the panel is fixed once (D43). Move it away to rebuild.")
    os.makedirs(DIR, exist_ok=True)
    sm = device_info().sm_count
    panel, sources = [], {}
    for path in csvs:
        df = pd.read_csv(path)
        fam = df["family"].iloc[0]
        shapes = gemm_shapes(sm) if fam == "gemm" else quant_shapes(sm)
        part = build_panel(df, shapes)
        for p in part:
            p["sweep_csv"] = path
        panel += part
    save_panel(panel, PANEL)
    n = sum(len(p["configs"]) for p in panel)
    print(f"panel: {len(panel)} (family, recipe, shape) blocks, {n} configs -> {PANEL}")


def run():
    from fp4cost.backends import get_backend
    from fp4cost.harness.device import device_info
    from fp4cost.harness.sweep import SweepOptions, sweep
    from fp4cost.repro import load_panel
    from run_spread import parse_recipe
    panel = load_panel(PANEL)
    be, dev = get_backend("triton"), device_info()
    stamp = time.strftime('%Y%m%d_%H%M')
    for p in panel:
        # One CSV per panel block (family, recipe, pipeline). The sweep resumes and re-times per
        # (family, recipe, shape) inside its CSV, so blocks sharing a CSV would skip each other:
        # the row block of a shape marked its swz block as done (found in the D49 run, 2026-12-07).
        blk = re.sub(r"[^A-Za-z0-9.-]+", "-", f"{p['family']}_{p['recipe']}_{p.get('pipeline', 'all')}")
        out = os.path.join(DIR, f"run_{stamp}_{blk}.csv")
        rec = parse_recipe(p["recipe"].removesuffix("-ocp"))
        space = {c.key(): c for c in be.config_space(p["family"], rec)}
        cfgs = [space[k] for k in p["configs"]]
        shape = {**p["shape"], "source": p["source"]}
        print(f"{p['family']} {p['recipe']} {shape}: {len(cfgs)} configs", flush=True)
        sweep(p["family"], rec, [shape], cfgs, dev, out, SweepOptions(), backend=be)
    print(f"done -> {DIR}/run_{stamp}_*.csv")


def compare():
    import pandas as pd
    from fp4cost.repro import compare as cmp, load_panel
    panel = load_panel(PANEL)
    sweeps = sorted({p["sweep_csv"] for p in panel})
    runs = {"sweep": pd.concat([pd.read_csv(s, low_memory=False) for s in sweeps], ignore_index=True)}
    by_stamp = {}
    for path in sorted(glob.glob(os.path.join(DIR, "run_*_*.csv"))):
        stamp = "_".join(os.path.basename(path).removesuffix(".csv").split("_")[1:3])
        by_stamp.setdefault(f"run_{stamp}", []).append(pd.read_csv(path, low_memory=False))
    for name, parts in by_stamp.items():
        runs[name] = pd.concat(parts, ignore_index=True)
    r = cmp(runs, panel)
    print(json.dumps(r["summary"], indent=2))
    print(r["stability"].to_string(index=False))
    print("\ndrift by kernel time scale (D51, run-0 time of the config; descriptive, not the verdict):")
    print(r["timescale"].to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    r["timescale"].to_csv(os.path.join(DIR, "compare_timescale.csv"), index=False)
    r["pairs"].to_csv(os.path.join(DIR, "compare_pairs.csv"), index=False)
    with open(os.path.join(DIR, "compare_summary.json"), "w") as f:
        json.dump(r["summary"], f, indent=2)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["build", "run", "compare"])
    ap.add_argument("csvs", nargs="*")
    ap.add_argument("--dir", default=DIR, help="panel and repeat CSVs (default results/repro)")
    a = ap.parse_args()
    _set_dir(a.dir)
    build(a.csvs) if a.cmd == "build" else run() if a.cmd == "run" else compare()
