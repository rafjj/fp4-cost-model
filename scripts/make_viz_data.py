"""Build the dashboard's data files from the Triton GEMM sweep CSV, with the project's own
analysis functions (fp4cost.analysis), so every number matches analyze_spread.py."""
import json, math, os, sys
import pandas as pd
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
from fp4cost.analysis import (GATE_GROUP, GATE_MEDIAN, GATE_P90, GATE_PIPELINE, RQ5_DECODE_MAX_M, _speedups,
                              _with_shape_set, apply_clock_rule, layout_table, rq3_table, spread_table)

CSV = os.path.join(ROOT, "results", "triton_gemm_nvidia_geforce_rtx_5060_ti.csv")
OUT = sys.argv[1]  # directory for gate/shapes/tiles/rq3/run.json (e.g. results/viz)
os.makedirs(OUT, exist_ok=True)
CODE = open(__file__).read()
RECIPE = {"mxfp4-rn-ocp": "MXFP4", "nvfp4-rn": "NVFP4"}

raw = pd.read_csv(CSV, low_memory=False)
ok = _with_shape_set(apply_clock_rule(raw))
ok = ok[ok["status"] == "ok"]
meta = lambda inp: [{"label": "make_viz_data.py", "value": CODE, "type": "code", "lang": "python"},
                    {"label": "Input", "value": inp}]
clean = lambda v: None if isinstance(v, float) and not math.isfinite(v) else v

def dump(name, rows, inp="results/triton_gemm_nvidia_geforce_rtx_5060_ti.csv (2026-12-02/03 overnight sweep)"):
    rows = [{k: clean(v) for k, v in r.items()} for r in rows]
    json.dump({"rows": rows, "meta": meta(inp)}, open(f"{OUT}/{name}.json", "w"))
    print(name, len(rows))

# gate: one row per gate group (D35/D45)
sp = spread_table(raw)
dump("gate", [{"recipe": RECIPE[r.recipe], "pipeline": r.pipeline, "shape_set": r.shape_set,
               "n_shapes": int(r.n_shapes), "n_configs": int(r.n_configs), "static_config": r.static_config,
               "speedup_median": r.speedup_median, "speedup_p90": r.speedup_p90, "speedup_max": r.speedup_max,
               "gate_median": GATE_MEDIAN, "gate_p90": GATE_P90,
               "gate_pass": None if r.gate_pass is None else bool(r.gate_pass), "decides": bool(r.gate_decides)}
              for r in sp.itertuples()])

# per shape, deciding (swz) pipeline: guarded oracle-vs-static speedup and the spread of the whole space
lay = layout_table(raw).set_index(["recipe", "shape_M", "shape_N", "shape_K"])
rows, tiles = [], []
swz = ok[ok["pipeline"] == GATE_PIPELINE]
for key, g in swz.groupby(list(GATE_GROUP)):
    rec, sset = key[2], key[4]
    r = _speedups(g)
    ratio = r["ratio"]                                   # shapes x configs: time / best time
    t = g.pivot_table(index=["shape_M", "shape_N", "shape_K"], columns="config", values="median_us", aggfunc="min")
    first = g.drop_duplicates(["shape_M", "shape_N", "shape_K"]).set_index(["shape_M", "shape_N", "shape_K"])
    for shp, rr in ratio.iterrows():
        M, N, K = (int(v) for v in shp)
        best_cfg = t.loc[shp].idxmin()
        best_us = float(t.loc[shp].min())
        q = rr.dropna()
        L = lay.loc[(rec, M, N, K)] if (rec, M, N, K) in lay.index else None
        rows.append({"recipe": RECIPE[rec], "shape": f"{M}x{N}x{K}", "M": M, "N": N, "K": K,
                     "source": first.at[shp, "shape_source"], "shape_set": sset,
                     "phase": "decode" if M <= RQ5_DECODE_MAX_M else "prefill",
                     "regime": first.at[shp, "regime"],
                     "best_us": round(best_us, 2), "best_config": best_cfg,
                     "tflops": round(2 * M * N * K / best_us / 1e6, 1),
                     "speedup": round(float(r["speedup"].get(shp, float("nan"))), 4),
                     "static_config": r["static"],
                     "cfg_p10": round(float(q.quantile(0.1)), 3), "cfg_p50": round(float(q.median()), 3),
                     "cfg_p90": round(float(q.quantile(0.9)), 3), "cfg_max": round(float(q.max()), 2),
                     "n_configs": int(q.size),
                     "swz_over_row": None if L is None else round(float(L["swz_over_row"]), 4)})
        # best of each CTA tile (BLOCK_M x BLOCK_N) on this shape, relative to the shape's best
        gs = g[(g["shape_M"] == M) & (g["shape_N"] == N) & (g["shape_K"] == K)]
        for (bm, bn), gt in gs.groupby(["cfg_BLOCK_M", "cfg_BLOCK_N"]):
            tiles.append({"recipe": RECIPE[rec], "shape": f"{M}x{N}x{K}", "M": M, "N": N, "K": K,
                          "shape_set": sset, "tile": f"{int(bm)}x{int(bn)}",
                          "tile_rel": round(float(gt["median_us"].min()) / best_us, 4)})
rows.sort(key=lambda r: (r["recipe"], r["M"] * r["N"] * r["K"]))
dump("shapes", rows)
dump("tiles", tiles)

# RQ3: does the best config change with the recipe?
r3 = rq3_table(raw)
r3 = r3[r3["shape_set"] == "llama"]
dump("rq3", [{"pipeline": r.pipeline, "regime": r.regime, "src": RECIPE[r.src], "dst": RECIPE[r.dst],
              "n_shapes": int(r.n_shapes), "share_slower": round(float(r.share_slower), 3),
              "slowdown_median": round(float(r.slowdown_median), 3), "recipe_matters": bool(r.recipe_matters)}
             for r in r3.itertuples()])

# run facts. A lost row (not ok) whose (shape, config) was re-timed ok as attempt 3 (D48) is
# "lost and then recovered"; rows_ok counts the sweep's own rows only (attempts 1-2).
b = json.load(open(os.path.join(ROOT, "results", "triton_gemm_budget.json")))
KEY = ["shape_M", "shape_N", "shape_K", "config"]


def run_facts(x):
    name = RECIPE.get(x["recipe"] + "-ocp", RECIPE.get(x["recipe"]))
    r = raw[raw["recipe"].map(RECIPE) == name]
    sweep, retime = r[r["attempt"] < 3], r[(r["attempt"] == 3) & (r["status"] == "ok")]
    lost = sweep[sweep["status"] != "ok"]
    recovered = lost.merge(retime[KEY].drop_duplicates(), on=KEY)
    return {"recipe": name, "hours": round(x["hours"], 2), "shapes": x["shapes_timed"],
            "configs_per_shape": x["configs"], "rows_ok": int((sweep["status"] == "ok").sum()),
            "rows_lost": int(len(lost)), "rows_lost_then_recovered": int(len(recovered)),
            "rows_lost_unrecovered": int(len(lost) - len(recovered)),
            "sm_clock_min": int(r["block_clock_min"].min())}


dump("run", [run_facts(x) for x in b["recipes"]], inp="results/triton_gemm_budget.json and the sweep CSV")

# all three kernel families vs the gate (GEMM, quantizer, Hadamard + quantizer), from their own sweep CSVs
FAMILY = {"gemm": "GEMM", "quant": "Quantizer", "had_quant": "Hadamard + quantizer"}
RECIPE_ALL = {**RECIPE, "mxfp4-rn-h32-ocp": "MXFP4 + H32", "nvfp4-rn-h16": "NVFP4 + H16"}
FAM_CSV = {f: os.path.join(ROOT, "results", f"triton_{f}_nvidia_geforce_rtx_5060_ti.csv") for f in FAMILY}
fam_raw = pd.concat([raw] + [pd.read_csv(FAM_CSV[f], low_memory=False) for f in ("quant", "had_quant")],
                    ignore_index=True)
spa = spread_table(fam_raw)
dump("families", [{"family": FAMILY[r.family], "recipe": RECIPE_ALL[r.recipe], "pipeline": r.pipeline,
                   "shape_set": r.shape_set, "n_shapes": int(r.n_shapes), "n_configs": int(r.n_configs),
                   "speedup_median": round(float(r.speedup_median), 3), "speedup_p90": round(float(r.speedup_p90), 3),
                   "gate_median": GATE_MEDIAN, "gate_p90": GATE_P90,
                   "gate_pass": None if r.gate_pass is None else bool(r.gate_pass), "decides": bool(r.gate_decides)}
                  for r in spa.itertuples()],
     inp="results/triton_{gemm,quant,had_quant}_nvidia_geforce_rtx_5060_ti.csv (GEMM 2026-12-02/03 on driver "
         "595.99.02; quantizers 2026-12-07 on 595.112.07, D49/D50)")
