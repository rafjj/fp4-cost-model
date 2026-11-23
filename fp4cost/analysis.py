"""RQ1: spread analysis and the pre-registered gating rule.

For each group (family, recipe, L2 regime):
  * oracle(shape)   = fastest legal config for that shape
  * static default  = the single config, legal on every shape, that minimises
                      the geometric mean of time / oracle over all shapes
                      (the fair "best fixed config" a hand-written kernel could ship)
  * speedup(shape)  = static_time / oracle_time
  * gate passes if median speedup >= GATE_MEDIAN or p90 speedup >= GATE_P90

The thresholds are fixed here, in code, before any data exists. Change them
only before the week-5 run and record the change in git.
"""

from __future__ import annotations

import math

import pandas as pd

GATE_MEDIAN = 1.15
GATE_P90 = 1.5

SHAPE_COLS = ["shape_M", "shape_N", "shape_K"]


def _shape_cols(df: pd.DataFrame) -> list[str]:
    return [c for c in SHAPE_COLS if c in df.columns and df[c].notna().any()]


def spread_table(df: pd.DataFrame, group_cols=("family", "recipe", "regime")) -> pd.DataFrame:
    ok = df[df["status"] == "ok"].copy()
    rows = []
    for key, g in ok.groupby(list(group_cols)):
        rows.append({**dict(zip(group_cols, key)), **_spread_one(g)})
    return pd.DataFrame(rows)


def _spread_one(g: pd.DataFrame) -> dict:
    scols = _shape_cols(g)
    t = g.pivot_table(index=scols, columns="config", values="median_us", aggfunc="min")
    oracle = t.min(axis=1)
    ratio = t.div(oracle, axis=0)

    universal = ratio.columns[ratio.notna().all(axis=0)]
    note = ""
    if len(universal) == 0:
        # no config is legal everywhere: fall back to the most widely legal ones
        cover = ratio.notna().sum(axis=0)
        universal = cover[cover == cover.max()].index
        note = f"no universally legal config; static default covers {int(cover.max())}/{len(ratio)} shapes"
    geo = ratio[universal].apply(lambda c: math.exp(c.dropna().map(math.log).mean()))
    static = geo.idxmin()
    speedup = ratio[static].dropna()

    med, p90 = float(speedup.median()), float(speedup.quantile(0.9))
    return {
        "n_shapes": len(ratio),
        "n_configs": ratio.shape[1],
        "static_config": static,
        "speedup_median": round(med, 3),
        "speedup_p90": round(p90, 3),
        "speedup_max": round(float(speedup.max()), 3),
        "worst_shape": str(speedup.idxmax()),
        "gate_pass": bool(med >= GATE_MEDIAN or p90 >= GATE_P90),
        "note": note,
    }


def legality_table(df: pd.DataFrame) -> pd.DataFrame:
    """Status counts per family and recipe: the raw material for the sm_120 legality map."""
    return (df.groupby(["family", "recipe", "status"]).size().unstack(fill_value=0).reset_index())


def noise_table(df: pd.DataFrame) -> pd.DataFrame:
    """Relative IQR per group: if this is comparable to the spread, the spread is not trustworthy."""
    ok = df[df["status"] == "ok"].copy()
    ok["rel_iqr"] = ok["iqr_us"] / ok["median_us"]
    return ok.groupby(["family", "recipe", "regime"])["rel_iqr"].describe(percentiles=[0.5, 0.9]).reset_index()
