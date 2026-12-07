"""RQ1: spread analysis and the pre-registered gating rule.

For each gate group (backend, family, recipe, shape set), decision D35:
  * oracle(shape)   = fastest legal config for that shape
  * static default  = the single config, legal on every shape, that minimises
                      the geometric mean of time / oracle over all shapes
                      (the fair "best fixed config" a hand-written kernel could ship)
  * speedup(shape)  = static_time / oracle_time
  * gate passes if median speedup >= GATE_MEDIAN or p90 speedup >= GATE_P90

Only the Llama layer shapes decide the gate. Wave-boundary and other probe
shapes are built to make config choice matter, so they are reported as a
separate stress-test shape set and never count toward it.

The gate pools all Llama shapes of a (backend, family, recipe, pipeline): 40 GEMM
shapes, 20 quantizer shapes (10 token counts incl. decode, D37; pipeline, D45).
It used to group by L2 regime as well (3-11 shapes per group, p90 close to the
max, a family passing if any of 6 groups passed). The
per-regime numbers are still computed for every group by regime_breakdown():
always reported, descriptive only, never part of the verdict (D35).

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

import numpy as np
import pandas as pd

GATE_MEDIAN = 1.15
GATE_P90 = 1.5

# Success criteria, fixed before data like the gate (plan: "proposed values; adjust before week 5").
# RQ2: a method succeeds if it lands within RQ2_REGRET of the oracle at k <= RQ2_K
#      on at least RQ2_SHARE of held-out shapes.
RQ2_REGRET = 0.05
RQ2_K = 4
RQ2_SHARE = 0.80
# Scored on the Llama set (decision D40); stress shapes train the models and are reported on the
# side (share_within_other), never in the verdict.
# Held-out shapes for RQ2 (decision D23): the verdict uses GroupKFold over (M, N, K) shapes,
# i.e. new batch sizes for known layers and new shapes. Leave-one-(N, K)-out is reported
# alongside as a robustness check and never changes the verdict.
RQ2_SPLIT = "shape"
RQ2_ROBUSTNESS_SPLIT = "projection"
# RQ3: the recipe matters if the best config for one recipe is more than RQ3_SLOWDOWN
#      slower than the oracle under another recipe on at least RQ3_SHARE of shapes.
#      Shapes where that config is illegal under the other recipe are a separate outcome
#      (share_illegal) and do not count toward the verdict.
RQ3_SLOWDOWN = 0.05
RQ3_SHARE = 0.20
# RQ4: transfer helps if a model fit on the 5060 Ti reaches within RQ4_REGRET of the oracle
#      on a new card with at most RQ4_MAX_FRACTION of the measurements needed from scratch.
#      "Reaches within" is RQ2's criterion (decision D40): at least RQ4_SHARE of the held-out
#      Llama shapes within RQ4_REGRET, at the smallest k in 1..RQ4_K_MAX (every k tested).
#      D42: the measurements counted are calibration shapes on the new card (N_cal, each swept
#      over the full config space), at the RQ2 selection budget k <= RQ2_K: the verdict compares
#      the smallest N_cal at which transfer and scratch reach the criterion (transfer_verdict).
#      The curve over the selection budget k (1..RQ4_K_MAX, D40) is a diagnostic.
RQ4_REGRET = 0.05
RQ4_MAX_FRACTION = 0.5
RQ4_SHARE = RQ2_SHARE
RQ4_K_MAX = 64
# RQ5 (D42): do cost models transfer across kernel implementations on the same GPU?
#   (b) transfer, primary: source = Triton sweep data, target = CUTLASS or the hand-written CUDA
#       backend (separate verdicts, never pooled), GEMM first. Same criterion and verdict as RQ4,
#       with "card" replaced by "backend": >= RQ5_SHARE of held-out Llama shapes within RQ5_REGRET
#       at k <= RQ5_K, smallest N_cal for transfer vs scratch, and transfer must also beat
#       random-at-k and the static default at its N_cal.
#   (a) structure, secondary: Spearman rho of per-shape spread (static / oracle) between source
#       and target on the Llama shapes, overall and within phase (decode M <= 64, prefill), with
#       a bootstrap interval; passes if the within-phase interval's lower bound is >= RQ5_RHO.
RQ5_REGRET = RQ2_REGRET
RQ5_SHARE = RQ2_SHARE
RQ5_K = RQ2_K
RQ5_RHO = 0.60
RQ5_DECODE_MAX_M = 64

# Clock rule (plan: "drop runs where clocks fall below a set threshold"), fixed before data.
# A shape's timing block (all its configs, timed together) is invalid if, during its timed
# samples (every NVML reading counts; NVML's "idle" flag is not a reliable power-state signal,
# see decision D14):
#   * NVML reported a throttle reason in THROTTLE_BAD_MASK, or
#   * the lowest SM clock was more than CLOCK_DROP below the reference clock: the locked
#     clock if the run had one (clock_locked_mhz > 0), else the median block clock over the run, or
#   * the lowest SM clock was below CLOCK_FLOOR x the card's maximum SM clock (NVML). This catches
#     a run that sits at idle clocks throughout, which the relative test cannot see (first quick
#     sweep: ~247 MHz everywhere), and a GPU stuck partway up its ramp. On the 5060 Ti: 65% of
#     3090 = 2008 MHz, vs ~230 idle and 2512 hot under full load (close to nvbench's default,
#     75% of the CUDA default clock = 1951 MHz, which relies on a deprecated attribute).
#     The sweep also warms the GPU up before timing each shape.
# Invalid shapes are re-timed once at the end of the sweep (attempt 2). A shape still invalid
# is kept in the CSV, flagged, and left out of the gate and models; the gate is also printed
# without the filter as a robustness check.
CLOCK_DROP = 0.05
CLOCK_FLOOR = 0.65
THROTTLE_BAD = {"sw_power_cap": 0x4, "hw_slowdown": 0x8, "sw_thermal": 0x20, "hw_thermal": 0x40,
                "hw_power_brake": 0x80}
THROTTLE_BAD_MASK = sum(THROTTLE_BAD.values())

SHAPE_COLS = ["shape_M", "shape_N", "shape_K"]
GATE_SET = "llama"
# D45: the scale layout is a pipeline contract (the quantizer writes it, the GEMM must read it),
# not a per-op knob, so the gate group, oracle, static default and every RQ are taken within one
# layout pipeline. swz_atom is a load method inside the swz pipeline (same producer contract).
LAYOUT_PIPELINE = {"row": "row", "swz": "swz", "swz_atom": "swz"}
# Data without a cfg_LAYOUT column: Triton runs before D41 read row-major scales. A new backend
# must write cfg_LAYOUT (a CUTLASS GEMM reads swz) or be listed here.
BACKEND_PIPELINE = {"triton": "row"}
# The pipeline that decides the gate (D45, user's call): swz, the layout of cuBLASLt, CUTLASS and
# QuTLASS and the one RQ5 compares in. row is reported with the same numbers and never decides.
# A (backend, family, recipe) with no swz data at all (pre-D41 runs) is decided by what it has.
GATE_PIPELINE = "swz"
GATE_GROUP = ("backend", "family", "recipe", "pipeline", "shape_set")  # D35: no regime; D45: pipeline


def _shape_cols(df: pd.DataFrame) -> list[str]:
    return [c for c in SHAPE_COLS if c in df.columns and df[c].notna().any()]


def shape_set(source) -> str:
    """'llama' for the Llama layer shapes that decide the gate, 'stress' for every probe shape."""
    return GATE_SET if str(source).startswith("llama") else "stress"


def pipeline_of(df: pd.DataFrame) -> pd.Series:
    """The layout pipeline of each row (D45): row or swz, from cfg_LAYOUT; rows without a layout
    get their backend's (BACKEND_PIPELINE). Raises for a backend with neither."""
    backend = df["backend"].fillna("triton") if "backend" in df.columns else pd.Series("triton", index=df.index)
    lay = df["cfg_LAYOUT"] if "cfg_LAYOUT" in df.columns else pd.Series(np.nan, index=df.index)
    out = lay.map(LAYOUT_PIPELINE).astype(object)
    unknown = lay.notna() & out.isna()
    if unknown.any():
        raise ValueError(f"unknown scale layouts {sorted(lay[unknown].unique())}; add them to LAYOUT_PIPELINE")
    missing = out.isna()
    if missing.any():
        fill = backend[missing].map(BACKEND_PIPELINE)
        if fill.isna().any():
            raise ValueError(f"backends {sorted(backend[missing][fill.isna()].unique())} wrote no cfg_LAYOUT and "
                             f"have no entry in BACKEND_PIPELINE")
        out[missing] = fill
    return out


def with_pipeline(df: pd.DataFrame) -> pd.DataFrame:
    if "pipeline" in df.columns:
        return df
    return df.assign(pipeline=pipeline_of(df))


def _with_shape_set(df: pd.DataFrame) -> pd.DataFrame:
    """Adds shape_set, the layout pipeline (D45), and backend = 'triton' for rows written before
    the backend column existed."""
    df = df.copy()
    if "shape_source" in df.columns:
        df["shape_set"] = df["shape_source"].map(shape_set)
    else:
        df["shape_set"] = "unlabelled"
    if "backend" not in df.columns:
        df["backend"] = "triton"
    df["backend"] = df["backend"].fillna("triton")
    return with_pipeline(df)


CLOCK_RUN_KEYS = ["backend", "family", "recipe", "gpu"]
_SHAPE_KEY = SHAPE_COLS

# detail prefix of the row the sweep writes for a config that killed the CUDA context (D28)
CONTEXT_LOST = "CUDA context lost"
# Lost-config re-time (D48): after a shape is done, configs whose launch killed the CUDA context
# can be timed again, on their own, in a block marked with this attempt. Such a block is a
# supplement, not a new attempt of the shape: it never decides which attempt the shape keeps,
# and its rows only replace that attempt's context-lost rows of the same config, and only if the
# block passes the clock rule against its run's reference.
LOST_RETIME_ATTEMPT = 3


def clock_reference(block_clock_med: pd.Series, locked_mhz: pd.Series) -> float:
    """The reference SM clock for one run: the locked clock if set, else the median block clock."""
    locked = locked_mhz[locked_mhz > 0] if locked_mhz is not None else pd.Series(dtype=float)
    if len(locked):
        return float(locked.iloc[0])
    med = block_clock_med[block_clock_med > 0]
    return float(med.median()) if len(med) else math.nan


def block_invalid(throttle: int, clock_min: float, ref: float, max_clock: float = -1) -> tuple[bool, str]:
    """Apply the clock rule to one shape block. Unknown clocks (no usable reading) pass."""
    reasons = [n for n, bit in THROTTLE_BAD.items() if int(throttle) > 0 and int(throttle) & bit]
    if reasons:
        return True, "throttle: " + "+".join(reasons)
    if clock_min > 0 and max_clock > 0 and clock_min < CLOCK_FLOOR * max_clock:
        return True, f"clock {clock_min:.0f} MHz < {CLOCK_FLOOR:.0%} of max {max_clock:.0f} MHz"
    if clock_min > 0 and ref > 0 and clock_min < (1 - CLOCK_DROP) * ref:
        return True, f"clock {clock_min:.0f} MHz < {1 - CLOCK_DROP:.0%} of {ref:.0f} MHz"
    return False, ""


def clock_filter(df: pd.DataFrame) -> pd.DataFrame:
    """Keep each shape's latest timing attempt and add clock_valid / clock_note.

    Rows without clock-rule columns (older CSVs, synthetic data) are kept as valid.
    """
    need = {"attempt", "block_throttle", "block_clock_min", "block_clock_med"}
    df = df.copy()
    if not need <= set(df.columns):
        if "attempt" not in df.columns:
            df["attempt"] = 1
        df["clock_valid"], df["clock_note"] = True, ""
        return df
    keys = [k for k in CLOCK_RUN_KEYS if k in df.columns]
    shape = [c for c in _SHAPE_KEY if c in df.columns and df[c].notna().any()]
    df["attempt"] = df["attempt"].fillna(1)
    supp = df[df["attempt"] == LOST_RETIME_ATTEMPT]      # lost-config re-times (D48), merged below
    df = df[df["attempt"] != LOST_RETIME_ATTEMPT]
    # rows without clock data (a config that killed the CUDA context, D28) never decide a
    # shape's latest attempt or stand in for its clock block
    grp = df.assign(_timed_attempt=df["attempt"].where(df["block_throttle"].notna())).groupby(keys + shape, dropna=False)
    last = grp["_timed_attempt"].transform("max").fillna(grp["attempt"].transform("max"))
    df = df[df["attempt"] == last].copy()
    df["clock_valid"], df["clock_note"] = True, ""
    locked = df["clock_locked_mhz"] if "clock_locked_mhz" in df.columns else None
    refs = {}
    for gk, g in df.groupby(keys, dropna=False):
        # one row per shape, preferring a timed one
        blocks = g.sort_values("block_throttle", na_position="last", kind="stable").drop_duplicates(shape)
        ref = clock_reference(blocks["block_clock_med"], None if locked is None else blocks["clock_locked_mhz"])
        refs[gk if isinstance(gk, tuple) else (gk,)] = ref
        for idx, b in blocks.iterrows():
            if pd.isna(b["block_throttle"]):
                continue
            mx = b["sm_clock_max_mhz"] if "sm_clock_max_mhz" in b and pd.notna(b["sm_clock_max_mhz"]) else -1
            bad, note = block_invalid(b["block_throttle"], b["block_clock_min"], ref, mx)
            if bad:
                same = (g[shape] == b[shape]).all(axis=1)
                df.loc[same[same].index, ["clock_valid", "clock_note"]] = [False, note]
    if len(supp):
        df = _merge_lost_retimes(df, supp, keys, shape, refs)
    return df


def _merge_lost_retimes(df: pd.DataFrame, supp: pd.DataFrame, keys: list, shape: list, refs: dict) -> pd.DataFrame:
    """Put lost-config re-time rows (D48) in place of the context-lost rows they re-time.

    A supplement row replaces a row of the kept attempt with the same run, shape and config, and
    only one whose detail starts with CONTEXT_LOST: a config the kept attempt timed is never
    replaced, and a re-time of a config with no lost row is ignored. A supplement block that fails
    the clock rule (against the reference of its run's kept attempts) is ignored, and the lost
    row stays. The merged rows take the kept shape's clock_valid / clock_note."""
    supp = supp.copy()
    supp["clock_valid"], supp["clock_note"] = True, ""
    row_key = keys + shape + ["config"]
    lost = df[df["detail"].fillna("").astype(str).str.startswith(CONTEXT_LOST)]
    lost_idx = {tuple(r): i for i, r in zip(lost.index, lost[row_key].itertuples(index=False, name=None))}
    take, drop = [], []
    for gk, b in supp.groupby(keys + shape, dropna=False):
        gk = gk if isinstance(gk, tuple) else (gk,)
        timed = b[b["block_throttle"].notna()]
        if len(timed):
            r = timed.iloc[0]
            mx = r["sm_clock_max_mhz"] if "sm_clock_max_mhz" in r and pd.notna(r["sm_clock_max_mhz"]) else -1
            bad, _ = block_invalid(r["block_throttle"], r["block_clock_min"], refs.get(gk[:len(keys)], math.nan), mx)
            if bad:
                continue
        for i, r in b.iterrows():
            j = lost_idx.get(tuple(r[row_key]))
            if j is None or j in drop:
                continue
            drop.append(j)
            take.append(i)
            supp.loc[i, ["clock_valid", "clock_note"]] = [df.at[j, "clock_valid"], df.at[j, "clock_note"]]
    if not take:
        return df
    out = pd.concat([df.drop(index=drop), supp.loc[take]])
    out["clock_valid"] = out["clock_valid"].astype(bool)
    return out


def apply_clock_rule(df: pd.DataFrame, enabled: bool = True) -> pd.DataFrame:
    """Rows the analysis uses: latest attempt per shape, minus clock-invalid shapes if enabled."""
    df = clock_filter(df)
    return df[df["clock_valid"]] if enabled else df


def clock_table(df: pd.DataFrame) -> pd.DataFrame:
    """Shapes per run: timed, re-timed, and still invalid under the clock rule."""
    f = clock_filter(df)
    keys = [k for k in CLOCK_RUN_KEYS if k in f.columns]
    shape = [c for c in _SHAPE_KEY if c in f.columns and f[c].notna().any()]
    blocks = f.drop_duplicates(keys + shape)
    out = blocks.groupby(keys, dropna=False).agg(
        n_shapes=("clock_valid", "size"), n_invalid=("clock_valid", lambda v: int((~v).sum())),
        n_retimed=("attempt", lambda a: int((a > 1).sum())))
    return out.reset_index()


def _has_halves(g: pd.DataFrame) -> bool:
    return {"median_a_us", "median_b_us"} <= set(g.columns) and g[["median_a_us", "median_b_us"]].notna().all().all()


def spread_table(df: pd.DataFrame, group_cols=GATE_GROUP, clock_rule: bool = True) -> pd.DataFrame:
    """One row per gate group. gate_pass is set only for the Llama shape set (None elsewhere).
    clock_rule=False keeps clock-invalid shapes (the robustness check)."""
    df = apply_clock_rule(df, clock_rule)
    ok = _with_shape_set(df[df["status"] == "ok"])
    rows = []
    has_gate_pipe = {k for k, g in ok.groupby(["backend", "family", "recipe"]) if (g["pipeline"] == GATE_PIPELINE).any()}
    for key, g in ok.groupby(list(group_cols)):
        row = {**dict(zip(group_cols, key)), **_spread_one(g)}
        sset = row.get("shape_set")
        row["gate_decides"] = sset in (GATE_SET, "unlabelled")
        if sset == "unlabelled":
            row["note"] = "; ".join(filter(None, [row["note"], "no shape_source column: gate over all shapes"]))
        elif sset is not None and sset != GATE_SET:
            row["gate_pass"] = None  # stress-test shapes never count toward the gate
        pipe = row.get("pipeline")
        if pipe is not None and pipe != GATE_PIPELINE and (row["backend"], row["family"], row["recipe"]) in has_gate_pipe:
            row["gate_decides"] = False  # D45: reported with the same numbers, the swz pipeline decides
            row["note"] = "; ".join(filter(None, [row["note"], f"reported only: the {GATE_PIPELINE} pipeline decides"]))
        rows.append(row)
    return pd.DataFrame(rows)


def _times(g: pd.DataFrame, col: str) -> pd.DataFrame:
    return g.pivot_table(index=_shape_cols(g), columns="config", values=col, aggfunc="min")


def static_ranking(ratio: pd.DataFrame) -> list[str]:
    """Configs ordered as static-default candidates: most shapes legal first, then lowest geo-mean
    time/oracle over the shapes where they are legal. ratio: shapes x configs, NaN where not ok.
    The first entry is the static default; the rest are its fallbacks, in order."""
    cover = ratio.notna().sum(axis=0)
    geo = ratio.apply(lambda c: math.exp(c.dropna().map(math.log).mean()) if c.notna().any() else math.inf)
    keys = pd.DataFrame({"neg_cover": -cover, "geo": geo})
    return list(keys.sort_values(["neg_cover", "geo"], kind="stable").index)


def _static_default(ratio: pd.DataFrame) -> tuple[str, str]:
    """Config legal on every shape with the lowest geo-mean time/oracle (or the most widely legal ones)."""
    best = static_ranking(ratio)[0]
    cover = int(ratio[best].notna().sum())
    note = "" if cover == len(ratio) else f"no universally legal config; static default covers {cover}/{len(ratio)} shapes"
    return best, note


def _speedups(g: pd.DataFrame, static: str | None = None) -> dict:
    """Per-shape speedup of the per-shape oracle over a static config (static time / oracle time).

    static=None picks the group's own static default; passing one scores that config instead
    (the regime breakdown scores the gate group's default on each regime's shapes)."""
    # naive: choose and score on the same per-config medians
    t = _times(g, "median_us")
    ratio = t.div(t.min(axis=1), axis=0)
    static_naive, note = _static_default(ratio) if static is None else (static, "")
    speedup_naive = ratio[static_naive].dropna() if static_naive in ratio else pd.Series(dtype=float)

    if _has_halves(g):
        # guarded: choose the oracle config and the static default on half A, score both on half B
        ta, tb = _times(g, "median_a_us"), _times(g, "median_b_us")
        if static is None:
            static, note = _static_default(ta.div(ta.min(axis=1), axis=0))
        oracle_cfg = ta.idxmin(axis=1)
        oracle_b = pd.Series([tb.at[s, c] for s, c in oracle_cfg.items()], index=oracle_cfg.index)
        speedup = (tb[static] / oracle_b).dropna() if static in tb else pd.Series(dtype=float)
        guarded = True
    else:
        static, speedup, guarded = static_naive, speedup_naive, False
        note = "; ".join(filter(None, [note, "no split-half medians: oracle not noise-guarded"]))
    if speedup.empty:
        note = "; ".join(filter(None, [note, f"static config {static} is not legal on any shape here"]))
    return {"ratio": ratio, "static": static, "speedup": speedup, "speedup_naive": speedup_naive,
            "guarded": guarded, "note": note}


def _q(s: pd.Series, f: str) -> float:
    if s.empty:
        return float("nan")
    return round(float(s.median() if f == "median" else s.quantile(0.9) if f == "p90" else s.max()), 3)


def _spread_one(g: pd.DataFrame) -> dict:
    r = _speedups(g)
    speedup, naive = r["speedup"], r["speedup_naive"]
    med, p90 = _q(speedup, "median"), _q(speedup, "p90")
    return {
        "n_shapes": len(r["ratio"]),
        "n_configs": r["ratio"].shape[1],
        "static_config": r["static"],
        "speedup_median": med,
        "speedup_p90": p90,
        "speedup_max": _q(speedup, "max"),
        "worst_shape": str(speedup.idxmax()) if not speedup.empty else "",
        "speedup_median_naive": _q(naive, "median"),
        "speedup_p90_naive": _q(naive, "p90"),
        "noise_guarded": r["guarded"],
        "gate_pass": bool(med >= GATE_MEDIAN or p90 >= GATE_P90),
        "note": r["note"],
    }


def regime_breakdown(df: pd.DataFrame, clock_rule: bool = True) -> pd.DataFrame:
    """Per gate group and L2 regime: descriptive only, never part of the verdict (decision D35).

    Always computed, whatever the gate says, so it can't become a search for a passing subgroup.
    Two views per regime:
      * speedup_* : the gate group's static default scored on this regime's shapes, i.e. the
        gate's own number split by regime (where does the spread come from?);
      * own_*     : the regime's own static default, the number the old per-regime gate used
        (would a per-regime default close the gap?).
    """
    df = apply_clock_rule(df, clock_rule)
    ok = _with_shape_set(df[df["status"] == "ok"])
    if "regime" not in ok.columns:
        return pd.DataFrame()
    rows = []
    for key, g in ok.groupby(list(GATE_GROUP)):
        static = _speedups(g)["static"]
        for regime, gr in g.groupby("regime"):
            mine, own = _speedups(gr, static=static), _speedups(gr)
            rows.append({**dict(zip(GATE_GROUP, key)), "regime": regime, "n_shapes": len(mine["ratio"]),
                         "static_config": static,
                         "speedup_median": _q(mine["speedup"], "median"), "speedup_p90": _q(mine["speedup"], "p90"),
                         "speedup_max": _q(mine["speedup"], "max"),
                         "own_static_config": own["static"],
                         "own_speedup_median": _q(own["speedup"], "median"), "own_speedup_p90": _q(own["speedup"], "p90"),
                         "note": mine["note"]})
    return pd.DataFrame(rows)


def layout_table(df: pd.DataFrame, clock_rule: bool = True) -> pd.DataFrame:
    """D45, descriptive only: per (backend, family, recipe, shape), the best config of each layout
    pipeline and best swz / best row. How much the layout contract matters, kept out of every
    verdict (the gate and RQs are taken within one pipeline). No repack kernel is modelled."""
    ok = _with_shape_set(apply_clock_rule(df, clock_rule))
    ok = ok[ok["status"] == "ok"]
    if ok["pipeline"].nunique() < 2:
        return pd.DataFrame()
    cols = _shape_cols(ok)
    keys = ["backend", "family", "recipe"] + cols + ["shape_set"]
    best = ok.loc[ok.groupby(keys + ["pipeline"])["median_us"].idxmin()]
    w = best.pivot_table(index=keys, columns="pipeline", values="median_us", aggfunc="min")
    cfg = best.pivot_table(index=keys, columns="pipeline", values="config", aggfunc="first")
    if not {"row", "swz"} <= set(w.columns):
        return pd.DataFrame()
    out = pd.DataFrame({"best_row_us": w["row"], "best_swz_us": w["swz"],
                        "row_config": cfg["row"], "swz_config": cfg["swz"],
                        "swz_over_row": w["swz"] / w["row"]}).dropna(subset=["best_row_us", "best_swz_us"])
    return out.reset_index()


def legality_table(df: pd.DataFrame) -> pd.DataFrame:
    """Status counts per family and recipe: the raw material for the sm_120 legality map."""
    df = _with_shape_set(df)
    return (df.groupby(["backend", "family", "recipe", "pipeline", "status"]).size().unstack(fill_value=0)
            .reset_index())


def noise_table(df: pd.DataFrame) -> pd.DataFrame:
    """Relative IQR per group: if this is comparable to the spread, the spread is not trustworthy."""
    ok = _with_shape_set(df[df["status"] == "ok"])
    ok["rel_iqr"] = ok["iqr_us"] / ok["median_us"]
    return (ok.groupby(["backend", "family", "recipe", "pipeline", "regime"])["rel_iqr"]
            .describe(percentiles=[0.5, 0.9]).reset_index())


# ---------------------------------------------------------------- success criteria

def rq2_verdict(ev: pd.DataFrame) -> pd.DataFrame:
    """Apply the RQ2 criterion to models.evaluate() output.

    A method succeeds if, at some budget k <= RQ2_K, the share of held-out Llama shapes with
    regret <= RQ2_REGRET is at least RQ2_SHARE, on the RQ2_SPLIT rows (evaluate() scores the
    Llama set by default, D40; the stress shapes' share is added as best_share_within_other). evaluate() computes that
    share (share_within) for its `within` threshold, which defaults to RQ2_REGRET. The robustness
    split's best share is added as a column for reference only.
    """
    if not (ev["within"] == RQ2_REGRET).all():
        raise ValueError(f"evaluate() was run with within={sorted(ev['within'].unique())}, not RQ2_REGRET={RQ2_REGRET}")
    if "split" not in ev.columns or not (ev["split"] == RQ2_SPLIT).any():
        raise ValueError(f"evaluate() output has no rows for the RQ2 split {RQ2_SPLIT!r}")
    ev = ev[ev["k"] <= RQ2_K]
    prim = ev[ev["split"] == RQ2_SPLIT]
    best = prim.groupby("method")["share_within"].max()
    out = best.rename("best_share_within").reset_index()
    out["success"] = out["best_share_within"] >= RQ2_SHARE
    if "scored_on" in prim.columns:
        out["scored_on"] = prim["scored_on"].iloc[0]
    if "share_within_other" in prim.columns and prim["share_within_other"].notna().any():
        # the stress shapes on the same card (D40): reported next to the verdict, never part of it
        out["best_share_within_other"] = out["method"].map(prim.groupby("method")["share_within_other"].max())
    rob = ev[ev["split"] == RQ2_ROBUSTNESS_SPLIT]
    if len(rob):
        # reported next to the verdict, never part of it
        out[f"best_share_within_{RQ2_ROBUSTNESS_SPLIT}"] = out["method"].map(rob.groupby("method")["share_within"].max())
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
    df = apply_clock_rule(df)
    ok = _with_shape_set(df[df["status"] == "ok"])
    rows = []
    for (be, fam, pipe, regime, sset), g in ok.groupby(["backend", "family", "pipeline", "regime", "shape_set"]):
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
                        "backend": be, "family": fam, "pipeline": pipe, "regime": regime, "shape_set": sset,
                        "src": src, "dst": dst,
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
    keys = [c for c in ["backend", "family", "pipeline", "regime", "shape_set", "src", "dst"] if c in d.columns]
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


RQ4_OUTCOMES = ("pass", "fail", "inconclusive", "not_reached", "no_room")
TRANSFER_OUTCOMES = RQ4_OUTCOMES


def transfer_verdict(n_transfer: float, n_scratch: float, n_max: int, min_transfer: int = 0) -> str:
    """RQ4 and RQ5 (decisions D40, D42). n_* = the smallest measurement count on the target
    (calibration shapes N_cal, or the selection budget k for the D40 diagnostic) at which a method
    reaches the criterion, inf if no value up to n_max does. Transfer may reach it with nothing
    measured on the target (n_transfer = min_transfer = 0, zero-shot); scratch needs >= 1.

      both reached        pass if n_transfer <= RQ4_MAX_FRACTION * n_scratch, else fail
                          (no_room if both are 1: scratch needs one, nothing to save)
      transfer only       scratch needs > n_max, so pass if n_transfer <= RQ4_MAX_FRACTION * (n_max + 1)
                          (the ratio is then proven <= the limit), else inconclusive
      scratch only        fail
      neither             not_reached (not a pass)
    """
    for name, n, lo in (("n_transfer", n_transfer, min_transfer), ("n_scratch", n_scratch, 1)):
        if not (math.isinf(n) or (n == int(n) and lo <= n <= n_max)):
            raise ValueError(f"{name}={n}: must be an integer in {lo}..{n_max} or inf")
    t_ok, s_ok = not math.isinf(n_transfer), not math.isinf(n_scratch)
    if not t_ok:
        return "fail" if s_ok else "not_reached"
    if not s_ok:
        return "pass" if n_transfer <= RQ4_MAX_FRACTION * (n_max + 1) else "inconclusive"
    if n_scratch == 1 and n_transfer == 1:
        return "no_room"
    return "pass" if n_transfer <= RQ4_MAX_FRACTION * n_scratch else "fail"


def rq4_verdict(k_transfer: float, k_scratch: float, k_max: int = RQ4_K_MAX) -> str:
    """The D40 form, over the selection budget k (1..k_max): a diagnostic since D42, which moved
    the verdict to calibration shapes (transfer_verdict over N_cal)."""
    return transfer_verdict(k_transfer, k_scratch, k_max, min_transfer=1)


def _phase(m) -> str:
    return "decode" if int(m) <= RQ5_DECODE_MAX_M else "prefill"


def _within_phase_ranks(v: pd.Series, phase: pd.Series) -> pd.Series:
    """Percentile rank inside each phase: removes the between-phase difference in spread."""
    return v.groupby(phase).rank(pct=True)


def rq5_sensitivity(source: pd.DataFrame, target: pd.DataFrame, n_boot: int = 2000, seed: int = 0,
                    clock_rule: bool = True) -> dict:
    """RQ5 (a): does a shape's config spread in the source backend predict it in the target?

    Per Llama shape and backend, spread = static / oracle time, each backend scored against its
    own static default (the gate's rule, split-half guarded when available). One (family, recipe)
    per call; the source is taken in the target's layout pipeline (D45). Spearman rho overall, and within phase (decode M <= 64 / prefill) on within-phase
    percentile ranks, so that "decode shapes spread more in both backends" alone cannot make rho
    high. Bootstrap: shapes resampled within phase. overlap = share of the shapes with spread
    >= GATE_MEDIAN in the source that also reach it in the target.
    """
    from scipy.stats import spearmanr
    sp = {}
    tgt_pipes = set(pipeline_of(target))
    for name, d in (("source", source), ("target", target)):
        d = _with_shape_set(apply_clock_rule(d, clock_rule))
        d = d[(d["status"] == "ok") & (d["shape_set"] == GATE_SET)]
        if name == "source":
            d = d[d["pipeline"].isin(tgt_pipes)]  # D45: the source is compared in the target's pipeline
        groups = d.groupby(["family", "recipe", "pipeline"]).ngroups
        if groups != 1:
            raise ValueError(f"{name}: rq5_sensitivity takes one (family, recipe, pipeline), got {groups}")
        sp[name] = _speedups(d)["speedup"]
    j = pd.concat(sp, axis=1).dropna()
    if len(j) < 4:
        raise ValueError(f"only {len(j)} shapes have a spread in both backends")
    m = pd.Series([s[0] if isinstance(s, tuple) else s for s in j.index], index=j.index)
    phase = m.map(_phase)

    def rhos(jj, ph):
        overall = spearmanr(jj["source"], jj["target"]).statistic
        within = spearmanr(_within_phase_ranks(jj["source"], ph), _within_phase_ranks(jj["target"], ph)).statistic
        return overall, within

    rho, rho_w = rhos(j, phase)
    rng = np.random.default_rng(seed)
    pos = {p: np.flatnonzero(phase.to_numpy() == p) for p in phase.unique()}
    boot = []
    for _ in range(n_boot):
        idx = np.concatenate([rng.choice(ix, size=len(ix), replace=True) for ix in pos.values()])
        jb, pb = j.iloc[idx].reset_index(drop=True), phase.iloc[idx].reset_index(drop=True)
        if jb["source"].nunique() > 1 and jb["target"].nunique() > 1:
            boot.append(rhos(jb, pb))
    boot = np.array(boot)
    lo, hi = np.nanquantile(boot, [0.025, 0.975], axis=0)
    hot = j["source"] >= GATE_MEDIAN
    return {"n_shapes": len(j), "n_decode": int((phase == "decode").sum()),
            "rho": float(rho), "rho_ci": (float(lo[0]), float(hi[0])),
            "rho_within_phase": float(rho_w), "rho_within_phase_ci": (float(lo[1]), float(hi[1])),
            "overlap": float((j.loc[hot, "target"] >= GATE_MEDIAN).mean()) if hot.any() else float("nan"),
            "n_source_above_gate": int(hot.sum()),
            "structure_pass": bool(lo[1] >= RQ5_RHO)}


def rq5_verdict(transfer: str, structure_pass: bool) -> str:
    """RQ5 overall: the transfer outcome (TRANSFER_OUTCOMES) and whether the structure part
    passed, reported together, never collapsed: e.g. "pass+structure", "fail+no_structure"."""
    if transfer not in TRANSFER_OUTCOMES:
        raise ValueError(f"transfer must be one of {TRANSFER_OUTCOMES}, got {transfer!r}")
    return f"{transfer}+{'structure' if structure_pass else 'no_structure'}"
