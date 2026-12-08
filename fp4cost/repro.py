"""Day-to-day reproducibility (decision D43): a small fixed panel re-timed on different nights.

Panel rule (fixed before any repeat): per (family, recipe) and per quick shape (smallest, median,
largest Llama shape, shapes.quick_shapes), from the sweep's own data:
  * the shape's oracle config,
  * the (family, recipe) static default (the gate's rule, analysis.static_ranking on the Llama set),
  * the configs at the 10/25/50/75/90th percentiles of the shape's config times (nearest rank),
deduplicated: at most 7 configs per shape. The sweep is run 0; repeats re-time exactly the panel.

Comparison, per (family, recipe, shape, config), on every pair of runs:
  * raw drift:   |log(t_run1 / t_run2)| of the medians;
  * ratio drift: the same for t / t(panel oracle) within each run: what the verdicts use;
  * within-run:  |log(ratio_a / ratio_b)| from the split-half medians, divided by sqrt(2) (each half
                 has half the reps, so two halves disagree by ~sqrt(2) x more than two full runs
                 would with no day effect);
  * oracle stability: per run, the panel's fastest config and the regret of the fixed oracle.
Verdict (REPRO_*): day-to-day is "ok" if the median ratio drift <= REPRO_NOISE_FACTOR x the median
within-run disagreement and the p90 ratio drift <= REPRO_P90_MAX (half the 5% regret threshold,
so a change of day alone rarely moves a config across "within 5%").
Time-scale breakdown (D51, descriptive only, never changes the verdict): the same drifts per
REPRO_TIME_BINS decade of the config's run-0 (first run) median time, per run pair.
"""

from __future__ import annotations

import json
import math
from itertools import combinations

import numpy as np
import pandas as pd

from .analysis import GATE_SET, _with_shape_set, apply_clock_rule, static_ranking
from .shapes import quick_shapes

REPRO_QUANTILES = (0.10, 0.25, 0.50, 0.75, 0.90)
REPRO_NOISE_FACTOR = 2.0
REPRO_P90_MAX = 0.025
REPRO_TIME_BINS = (0.0, 10.0, 100.0, 1000.0, math.inf)    # us; D51, fixed decades
REPRO_TIME_LABELS = ("<10us", "10-100us", "0.1-1ms", ">=1ms")
SHAPE_COLS = ["shape_M", "shape_N", "shape_K"]


def _scols(df):
    return [c for c in SHAPE_COLS if c in df.columns and df[c].notna().any()]


def build_panel(df: pd.DataFrame, shapes: list[dict]) -> list[dict]:
    """The fixed panel from one family's sweep CSV (all recipes in it). shapes: the family's shape
    list (gemm_shapes / quant_shapes); its quick_shapes are used."""
    ok = _with_shape_set(apply_clock_rule(df))
    ok = ok[ok["status"] == "ok"]
    q = quick_shapes(shapes)
    out = []
    for (fam, rec, pipe), g in ok.groupby(["family", "recipe", "pipeline"]):   # D45: per layout pipeline
        cols = _scols(g)
        llama = g[g["shape_set"] == GATE_SET]
        t = llama.pivot_table(index=cols, columns="config", values="median_us", aggfunc="min")
        static = static_ranking(t.div(t.min(axis=1), axis=0))[0]
        for s in q:
            key = tuple(int(s[c.removeprefix("shape_")]) for c in cols)
            gs = g[g[cols].astype(int).apply(tuple, axis=1) == key]
            if gs.empty:
                continue
            times = gs.set_index("config")["median_us"].sort_values()
            pick = [times.index[0], static]
            n = len(times)
            pick += [times.index[min(n - 1, int(round(qq * (n - 1))))] for qq in REPRO_QUANTILES]
            configs = list(dict.fromkeys(c for c in pick if c in times.index))
            out.append({"family": fam, "recipe": rec, "pipeline": pipe, "shape": {c.removeprefix("shape_"): v for c, v in zip(cols, key)},
                        "source": s["source"], "oracle": times.index[0], "static": static, "configs": configs})
    return out


def save_panel(panel: list[dict], path: str):
    with open(path, "w") as f:
        json.dump(panel, f, indent=2)


def load_panel(path: str) -> list[dict]:
    with open(path) as f:
        return json.load(f)


def _panel_rows(df: pd.DataFrame, panel: list[dict], run: str) -> pd.DataFrame:
    ok = _with_shape_set(apply_clock_rule(df))      # adds the layout pipeline (D45), as build_panel does
    ok = ok[ok["status"] == "ok"]
    rows = []
    for p in panel:
        cols = [f"shape_{k}" for k in p["shape"]]
        g = ok[(ok["family"] == p["family"]) & (ok["recipe"] == p["recipe"]) & ok["config"].isin(p["configs"])]
        if "pipeline" in p:     # a block is one pipeline: never mix in a same-named config of the other
            g = g[g["pipeline"] == p["pipeline"]]
        for c, v in zip(cols, p["shape"].values()):
            g = g[g[c].astype(float) == float(v)]      # families pooled: other columns may be NaN
        for _, r in g.iterrows():
            rows.append({"run": run, "family": p["family"], "recipe": p["recipe"], "pipeline": p.get("pipeline", r["pipeline"]),
                         "shape": "x".join(str(v) for v in p["shape"].values()), "config": r["config"],
                         "oracle": p["oracle"], "t": r["median_us"],
                         "t_a": r.get("median_a_us", math.nan), "t_b": r.get("median_b_us", math.nan)})
    return pd.DataFrame(rows)


def compare(runs: dict[str, pd.DataFrame], panel: list[dict]) -> dict:
    """runs: name -> sweep-format CSV contents (run 0 = the sweep itself). Returns the tables and
    the verdict described in the module docstring."""
    d = pd.concat([_panel_rows(df, panel, name) for name, df in runs.items()], ignore_index=True)
    key = ["family", "recipe", "pipeline", "shape"]
    orc = d[d["config"] == d["oracle"]].set_index(key + ["run"])[["t", "t_a", "t_b"]].add_suffix("_orc")
    d = d.join(orc, on=key + ["run"])
    d["ratio"] = d["t"] / d["t_orc"]
    d["ratio_a"], d["ratio_b"] = d["t_a"] / d["t_a_orc"], d["t_b"] / d["t_b_orc"]
    pairs = []
    names = list(runs)
    w = d.pivot_table(index=key + ["config"], columns="run", values=["t", "ratio"])
    for r1, r2 in combinations(names, 2):
        if ("t", r1) not in w.columns or ("t", r2) not in w.columns:
            continue
        pr = pd.DataFrame({"raw": np.abs(np.log(w[("t", r1)] / w[("t", r2)])),
                           "ratio": np.abs(np.log(w[("ratio", r1)] / w[("ratio", r2)]))}).dropna()
        pr["pair"] = f"{r1}|{r2}"
        pairs.append(pr.reset_index())
    pairs = pd.concat(pairs, ignore_index=True) if pairs else pd.DataFrame(columns=["raw", "ratio", "pair"])
    orc_map = d[key + ["oracle"]].drop_duplicates()
    if len(pairs):
        pairs = pairs.merge(orc_map, on=key)
        nonorc = pairs[pairs["config"] != pairs["oracle"]]      # the oracle's ratio is 1 by definition
    else:
        nonorc = pairs
    within = (np.abs(np.log(d["ratio_a"] / d["ratio_b"])) / math.sqrt(2))
    within = within[(d["config"] != d["oracle"]) & within.notna()]
    # oracle stability: per run and shape, the panel's fastest config and the fixed oracle's regret
    g = d.groupby(key + ["run"])
    orc_t = d[d["config"] == d["oracle"]].groupby(key + ["run"])["t"].first()
    stab = pd.DataFrame({"fastest": d.loc[g["t"].idxmin()].set_index(key + ["run"])["config"],
                         "oracle_regret": orc_t / g["t"].min() - 1}).reset_index().merge(orc_map, on=key)
    med_ratio = float(nonorc["ratio"].median()) if len(nonorc) else math.nan
    p90_ratio = float(nonorc["ratio"].quantile(0.9)) if len(nonorc) else math.nan
    med_within = float(within.median()) if len(within) else math.nan
    ok = bool(med_ratio <= REPRO_NOISE_FACTOR * med_within and p90_ratio <= REPRO_P90_MAX) \
        if not (math.isnan(med_ratio) or math.isnan(med_within)) else False
    return {"rows": d, "pairs": pairs, "stability": stab, "timescale": _timescale(d, pairs, names[0]),
            "summary": {"runs": names, "n_pairs": int(len(pairs)),
                        "raw_drift_median": float(pairs["raw"].median()) if len(pairs) else math.nan,
                        "raw_drift_p90": float(pairs["raw"].quantile(0.9)) if len(pairs) else math.nan,
                        "ratio_drift_median": med_ratio, "ratio_drift_p90": p90_ratio,
                        "within_run_median": med_within,
                        "oracle_changed_share": float((stab["fastest"] != stab["oracle"]).mean()),
                        "oracle_regret_max": float(stab["oracle_regret"].max()),
                        "verdict": "ok" if ok else "flag"}}


def _timescale(d: pd.DataFrame, pairs: pd.DataFrame, run0: str) -> pd.DataFrame:
    """D51: ratio/raw drift (non-oracle configs, as the verdict) and within-run disagreement per
    decade of the config's run-0 median time, per run pair. Descriptive only."""
    key = ["family", "recipe", "pipeline", "shape", "config"]
    cols = ["pair", "time_bin", "n", "ratio_median", "ratio_p90", "raw_median", "raw_p90", "within_median"]
    if not len(pairs):
        return pd.DataFrame(columns=cols)
    t0 = d[d["run"] == run0].set_index(key)["t"]
    cut = lambda t: pd.cut(t, list(REPRO_TIME_BINS), labels=list(REPRO_TIME_LABELS), right=False)
    p = pairs[pairs["config"] != pairs["oracle"]].join(t0.rename("t0"), on=key)
    p["time_bin"] = cut(p["t0"])
    w = d[(d["config"] != d["oracle"])].join(t0.rename("t0"), on=key)
    w["within"] = np.abs(np.log(w["ratio_a"] / w["ratio_b"])) / math.sqrt(2)
    w["time_bin"] = cut(w["t0"])
    wm = w.dropna(subset=["within"]).groupby("time_bin", observed=True)["within"].median()
    out = []
    for (pair, b), g in p.groupby(["pair", "time_bin"], observed=True):
        out.append({"pair": pair, "time_bin": b, "n": len(g),
                    "ratio_median": g["ratio"].median(), "ratio_p90": g["ratio"].quantile(0.9),
                    "raw_median": g["raw"].median(), "raw_p90": g["raw"].quantile(0.9),
                    "within_median": wm.get(b, math.nan)})
    return pd.DataFrame(out, columns=cols)
