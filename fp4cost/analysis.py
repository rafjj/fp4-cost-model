"""RQ1: spread analysis and the pre-registered gating rule.

For each group (backend, family, recipe, L2 regime):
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

Backends (Triton, CUDA) are analysed separately: the gate and RQ1-RQ3 apply per
backend, and configs are never compared across backends. Data written before
the backend column existed is Triton.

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
#      Shapes where that config is illegal under the other recipe are a separate outcome
#      (share_illegal) and do not count toward the verdict.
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
    """Adds shape_set, and backend = 'triton' for rows written before the backend column existed."""
    df = df.copy()
    if "shape_source" in df.columns:
        df["shape_set"] = df["shape_source"].map(shape_set)
    else:
        df["shape_set"] = "unlabelled"
    if "backend" not in df.columns:
        df["backend"] = "triton"
    df["backend"] = df["backend"].fillna("triton")
    return df


def _has_halves(g: pd.DataFrame) -> bool:
    return {"median_a_us", "median_b_us"} <= set(g.columns) and g[["median_a_us", "median_b_us"]].notna().all().all()


def spread_table(df: pd.DataFrame, group_cols=("backend", "family", "recipe", "regime", "shape_set")) -> pd.DataFrame:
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
    df = _with_shape_set(df)
    return (df.groupby(["backend", "family", "recipe", "status"]).size().unstack(fill_value=0).reset_index())


def noise_table(df: pd.DataFrame) -> pd.DataFrame:
    """Relative IQR per group: if this is comparable to the spread, the spread is not trustworthy."""
    ok = _with_shape_set(df[df["status"] == "ok"])
    ok["rel_iqr"] = ok["iqr_us"] / ok["median_us"]
    return ok.groupby(["backend", "family", "recipe", "regime"])["rel_iqr"].describe(percentiles=[0.5, 0.9]).reset_index()


# ---------------------------------------------------------------- success criteria

def rq2_verdict(ev: pd.DataFrame) -> pd.DataFrame:
    """Apply the RQ2 criterion to models.evaluate() output.

    A method succeeds if, at some budget k <= RQ2_K, the share of held-out shapes with
    regret <= RQ2_REGRET is at least RQ2_SHARE. evaluate() computes that share
    (share_within) for its `within` threshold, which defaults to RQ2_REGRET.
    """
    if not (ev["within"] == RQ2_REGRET).all():
        raise ValueError(f"evaluate() was run with within={sorted(ev['within'].unique())}, not RQ2_REGRET={RQ2_REGRET}")
    ev = ev[ev["k"] <= RQ2_K]
    best = ev.groupby("method")["share_within"].max()
    out = best.rename("best_share_within").reset_index()
    out["success"] = out["best_share_within"] >= RQ2_SHARE
    return out


def rq3_detail(df: pd.DataFrame) -> pd.DataFrame:
    """RQ3 per shape: for each ordered recipe pair (src, dst) in a family, src's best config and
    how it does under dst. Config keys must name the same kernel across recipes. Uses
    split-half choose/score when available.

    When src's best config is illegal under dst (not ok for that shape), slowdown is NaN and
    the shape is reported as a separate outcome, not counted toward RQ3. Those rows still keep
    the performance data for later analysis: src_cfg_us_src (src's best config under src), dst_oracle_us, and a fallback,
    src's best config among those legal under dst (fallback_config, fallback_slowdown).
    """
    ok = _with_shape_set(df[df["status"] == "ok"])
    rows = []
    for (be, fam, regime, sset), g in ok.groupby(["backend", "family", "regime", "shape_set"]):
        guarded = _has_halves(g)
        sel_col, score_col = ("median_a_us", "median_b_us") if guarded else ("median_us", "median_us")
        sel = {r: _times(gr, sel_col) for r, gr in g.groupby("recipe")}
        score = {r: _times(gr, score_col) for r, gr in g.groupby("recipe")}
        for src in sel:
            for dst in sel:
                if src == dst:
                    continue
                for s in sel[src].index.intersection(sel[dst].index):
                    src_sel, dst_sel, dst_score = sel[src].loc[s], sel[dst].loc[s], score[dst].loc[s]
                    src_cfg, dst_cfg = src_sel.idxmin(), dst_sel.idxmin()
                    t_oracle = dst_score[dst_cfg]
                    t_src_cfg = dst_score.get(src_cfg, math.nan)
                    legal = bool(pd.notna(t_src_cfg))
                    legal_dst = dst_score.index[dst_score.notna()]
                    cand = src_sel.reindex(legal_dst).dropna()
                    fb_cfg = cand.idxmin() if len(cand) else None
                    fb_t = dst_score[fb_cfg] if fb_cfg is not None else math.nan
                    rows.append({
                        "backend": be, "family": fam, "regime": regime, "shape_set": sset, "src": src, "dst": dst,
                        "shape": "x".join(str(v) for v in (s if isinstance(s, tuple) else (s,))),
                        "src_config": src_cfg, "dst_config": dst_cfg, "legal_under_dst": legal,
                        "src_cfg_us_src": score[src].at[s, src_cfg], "src_cfg_us_dst": t_src_cfg,
                        "dst_oracle_us": t_oracle, "slowdown": t_src_cfg / t_oracle - 1,
                        "fallback_config": fb_cfg, "fallback_us_dst": fb_t, "fallback_slowdown": fb_t / t_oracle - 1,
                        "noise_guarded": guarded,
                    })
    return pd.DataFrame(rows)


def rq3_table(df: pd.DataFrame, detail: pd.DataFrame | None = None) -> pd.DataFrame:
    """RQ3: for each ordered recipe pair, the share of shapes where src's best config is more than
    RQ3_SLOWDOWN slower than dst's oracle under dst, over the shapes where that config is legal
    under dst. Illegal shapes are a separate outcome (n_illegal, share_illegal) and don't count
    toward recipe_matters. share_slower_fallback (illegal configs replaced by src's best legal
    config, over all shapes) is reported for comparison only."""
    d = rq3_detail(df) if detail is None else detail
    if d.empty:
        return pd.DataFrame()
    rows = []
    keys = ["backend", "family", "regime", "shape_set", "src", "dst"]
    for key, g in d.groupby(keys):
        legal, illegal = g[g["legal_under_dst"]], g[~g["legal_under_dst"]]
        share = float((legal["slowdown"] > RQ3_SLOWDOWN).mean()) if len(legal) else math.nan
        fb = g["slowdown"].fillna(g["fallback_slowdown"]).fillna(math.inf)
        rows.append({**dict(zip(keys, key)),
                     "n_shapes": len(g), "n_legal": len(legal), "share_slower": round(share, 3),
                     "slowdown_median": round(float(legal["slowdown"].median()), 3),
                     "n_illegal": len(illegal), "share_illegal": round(len(illegal) / len(g), 3),
                     "fallback_slowdown_median_illegal": round(float(illegal["fallback_slowdown"].median()), 3)
                     if len(illegal) else math.nan,
                     "share_slower_fallback": round(float((fb > RQ3_SLOWDOWN).mean()), 3),
                     "noise_guarded": bool(g["noise_guarded"].all()),
                     "recipe_matters": bool(len(legal)) and share >= RQ3_SHARE})
    return pd.DataFrame(rows)


def rq4_verdict(k_transfer: float, k_scratch: float) -> bool:
    """RQ4: transfer helps if reaching within RQ4_REGRET of the oracle on the new card takes
    at most RQ4_MAX_FRACTION of the measurements needed from scratch (both from
    models.measurements_to_within(..., target=RQ4_REGRET))."""
    return k_transfer <= RQ4_MAX_FRACTION * k_scratch
