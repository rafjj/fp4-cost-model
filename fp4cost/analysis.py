"""RQ1: spread analysis and the pre-registered gating rule.

For each group (family, recipe, L2 regime):
  * oracle(shape)   = fastest legal config for that shape
  * static default  = the single config, legal on every shape, that minimises
                      the geometric mean of time / oracle over all shapes
                      (the fair "best fixed config" a hand-written kernel could ship)
  * speedup(shape)  = static_time / oracle_time
  * gate passes if median speedup >= GATE_MEDIAN or p90 speedup >= GATE_P90

Only the Llama layer shapes decide the gate. Wave-boundary and other probe
shapes are built to make config choice matter, so they are reported as a
separate stress-test shape set and never count toward it.

Oracle noise guard: the oracle is the fastest of many noisy measurements, so
taking it from the same samples it is scored on inflates the spread. When the
sweep recorded split-half medians (median_a_us / median_b_us, even and odd
samples), the oracle and the static default are both *chosen* on half A and
*scored* on half B. The unguarded number is kept as speedup_*_naive.

The thresholds (gate and RQ2-RQ4 success criteria below) are fixed here, in
code, before any data exists. Change them only before the week-5 run and
record the change in git.
"""

from __future__ import annotations

import math

import pandas as pd

GATE_MEDIAN = 1.15
GATE_P90 = 1.5

# Success criteria, fixed before data like the gate (plan: "proposed values; adjust before week 5").
# RQ2: a method succeeds if it lands within RQ2_REGRET of the oracle at k <= RQ2_K
#      on at least RQ2_SHARE of held-out shapes.
RQ2_REGRET = 0.05
RQ2_K = 4
RQ2_SHARE = 0.80
# RQ3: the recipe matters if the best config for one recipe is more than RQ3_SLOWDOWN
#      slower than the oracle under another recipe on at least RQ3_SHARE of shapes.
RQ3_SLOWDOWN = 0.05
RQ3_SHARE = 0.20
# RQ4: transfer helps if a model fit on the 5060 Ti reaches within RQ4_REGRET of the oracle
#      on a new card with at most RQ4_MAX_FRACTION of the measurements needed from scratch.
RQ4_REGRET = 0.05
RQ4_MAX_FRACTION = 0.5

SHAPE_COLS = ["shape_M", "shape_N", "shape_K"]
GATE_SET = "llama"


def _shape_cols(df: pd.DataFrame) -> list[str]:
    return [c for c in SHAPE_COLS if c in df.columns and df[c].notna().any()]


def shape_set(source) -> str:
    """'llama' for the Llama layer shapes that decide the gate, 'stress' for every probe shape."""
    return GATE_SET if str(source).startswith("llama") else "stress"


def _with_shape_set(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    if "shape_source" in df.columns:
        df["shape_set"] = df["shape_source"].map(shape_set)
    else:
        df["shape_set"] = "unlabelled"
    return df


def _has_halves(g: pd.DataFrame) -> bool:
    return {"median_a_us", "median_b_us"} <= set(g.columns) and g[["median_a_us", "median_b_us"]].notna().all().all()


def spread_table(df: pd.DataFrame, group_cols=("family", "recipe", "regime", "shape_set")) -> pd.DataFrame:
    """One row per group. gate_pass is set only for the Llama shape set (None elsewhere)."""
    ok = _with_shape_set(df[df["status"] == "ok"])
    rows = []
    for key, g in ok.groupby(list(group_cols)):
        row = {**dict(zip(group_cols, key)), **_spread_one(g)}
        sset = row.get("shape_set")
        if sset == "unlabelled":
            row["note"] = "; ".join(filter(None, [row["note"], "no shape_source column: gate over all shapes"]))
        elif sset is not None and sset != GATE_SET:
            row["gate_pass"] = None  # stress-test shapes never count toward the gate
        rows.append(row)
    return pd.DataFrame(rows)


def _times(g: pd.DataFrame, col: str) -> pd.DataFrame:
    return g.pivot_table(index=_shape_cols(g), columns="config", values=col, aggfunc="min")


def _static_default(ratio: pd.DataFrame) -> tuple[str, str]:
    """Config legal on every shape with the lowest geo-mean time/oracle (or the most widely legal ones)."""
    universal = ratio.columns[ratio.notna().all(axis=0)]
    note = ""
    if len(universal) == 0:
        cover = ratio.notna().sum(axis=0)
        universal = cover[cover == cover.max()].index
        note = f"no universally legal config; static default covers {int(cover.max())}/{len(ratio)} shapes"
    geo = ratio[universal].apply(lambda c: math.exp(c.dropna().map(math.log).mean()))
    return geo.idxmin(), note


def _spread_one(g: pd.DataFrame) -> dict:
    # naive: choose and score on the same per-config medians
    t = _times(g, "median_us")
    ratio = t.div(t.min(axis=1), axis=0)
    static_naive, note = _static_default(ratio)
    speedup_naive = ratio[static_naive].dropna()

    if _has_halves(g):
        # guarded: choose the oracle config and the static default on half A, score both on half B
        ta, tb = _times(g, "median_a_us"), _times(g, "median_b_us")
        static, note = _static_default(ta.div(ta.min(axis=1), axis=0))
        oracle_cfg = ta.idxmin(axis=1)
        oracle_b = pd.Series([tb.at[s, c] for s, c in oracle_cfg.items()], index=oracle_cfg.index)
        speedup = (tb[static] / oracle_b).dropna()
        guarded = True
    else:
        static, speedup, guarded = static_naive, speedup_naive, False
        note = "; ".join(filter(None, [note, "no split-half medians: oracle not noise-guarded"]))

    med, p90 = float(speedup.median()), float(speedup.quantile(0.9))
    return {
        "n_shapes": len(ratio),
        "n_configs": ratio.shape[1],
        "static_config": static,
        "speedup_median": round(med, 3),
        "speedup_p90": round(p90, 3),
        "speedup_max": round(float(speedup.max()), 3),
        "worst_shape": str(speedup.idxmax()),
        "speedup_median_naive": round(float(speedup_naive.median()), 3),
        "speedup_p90_naive": round(float(speedup_naive.quantile(0.9)), 3),
        "noise_guarded": guarded,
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


# ---------------------------------------------------------------- success criteria

def rq2_verdict(ev: pd.DataFrame) -> pd.DataFrame:
    """Apply the RQ2 criterion to models.evaluate() output.

    A method succeeds if, at some budget k <= RQ2_K, the share of held-out shapes with
    regret <= RQ2_REGRET is at least RQ2_SHARE. evaluate()'s within_5pct column is that
    share for RQ2_REGRET = 0.05; it is recomputed from per-shape regrets if the threshold moves.
    """
    if RQ2_REGRET != 0.05:
        raise ValueError("evaluate() reports within_5pct; add a matching column before changing RQ2_REGRET")
    ev = ev[ev["k"] <= RQ2_K]
    best = ev.groupby("method")["within_5pct"].max()
    out = best.rename("best_share_within").reset_index()
    out["success"] = out["best_share_within"] >= RQ2_SHARE
    return out


def rq3_table(df: pd.DataFrame) -> pd.DataFrame:
    """RQ3: for each ordered recipe pair (src, dst) in a family, how often src's best config
    is more than RQ3_SLOWDOWN slower than dst's oracle under dst. Config keys must name the
    same kernel across recipes. Uses split-half choose/score when available.
    """
    ok = _with_shape_set(df[df["status"] == "ok"])
    rows = []
    for (fam, regime, sset), g in ok.groupby(["family", "regime", "shape_set"]):
        guarded = _has_halves(g)
        sel_col, score_col = ("median_a_us", "median_b_us") if guarded else ("median_us", "median_us")
        sel = {r: _times(gr, sel_col) for r, gr in g.groupby("recipe")}
        score = {r: _times(gr, score_col) for r, gr in g.groupby("recipe")}
        for src in sel:
            for dst in sel:
                if src == dst:
                    continue
                shapes = sel[src].index.intersection(sel[dst].index)
                if len(shapes) == 0:
                    continue
                src_best = sel[src].loc[shapes].idxmin(axis=1)
                dst_best = sel[dst].loc[shapes].idxmin(axis=1)
                slow = []
                for s in shapes:
                    t_src_cfg = score[dst].at[s, src_best[s]] if src_best[s] in score[dst].columns else math.nan
                    t_oracle = score[dst].at[s, dst_best[s]]
                    slow.append(t_src_cfg / t_oracle - 1)  # NaN if src's best is illegal under dst
                slow = pd.Series(slow, index=shapes)
                share = float((slow.fillna(math.inf) > RQ3_SLOWDOWN).mean())  # illegal counts as "matters"
                rows.append({"family": fam, "regime": regime, "shape_set": sset, "src": src, "dst": dst,
                             "n_shapes": len(shapes), "share_slower": round(share, 3),
                             "slowdown_median": round(float(slow.median()), 3),
                             "n_illegal": int(slow.isna().sum()), "noise_guarded": guarded,
                             "recipe_matters": share >= RQ3_SHARE})
    return pd.DataFrame(rows)


def rq4_verdict(k_transfer: float, k_scratch: float) -> bool:
    """RQ4: transfer helps if reaching within RQ4_REGRET of the oracle on the new card takes
    at most RQ4_MAX_FRACTION of the measurements needed from scratch (both from
    models.measurements_to_within(..., target=RQ4_REGRET))."""
    return k_transfer <= RQ4_MAX_FRACTION * k_scratch
