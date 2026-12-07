"""RQ2/RQ3 starter: config selection under a measurement budget, evaluated on unseen shapes.

Protocol: cross-validation over held-out shapes, run for two splits (decision D23): the RQ2
split (GroupKFold over (M, N, K) shapes), which decides the verdict, and a robustness split
(leave one (N, K) projection out), reported under it. For each held-out shape, a method
proposes configs in order; we "measure" the first k (look up their true time)
and keep the fastest. Regret = chosen / oracle - 1.

Noise guard (decision D4, as in analysis.py): when the sweep recorded split-half
medians, the pick among the k measured configs and the oracle are both made on
half A (median_a_us) and scored on half B (median_b_us). Choosing and scoring on
the same medians would make the oracle look lucky-fast. Regret can then be
slightly negative (a method's pick beat the oracle's pick on half B); it is kept
as is, since clipping it would bias regret upward. Models train on median_us:
their training shapes never include the held-out shape, so no selection bias
reaches the score. Kendall's tau uses median_us too, since ranking quality does
not involve picking a winner.

Methods (the plan's trimmed baseline set):
  static      best fixed config from the training shapes, 0 measurements
  static_fb   the same, falling back down the training ranking when it is not ok on a shape
  random      k random legal configs
  gbdt        gradient-boosted trees on shape + knob features
  gbdt_phys   the same, plus wave/byte/roofline features   <- the RQ2 ablation
  gbdt_eff    gbdt_phys features, but predicts log(latency / roofline): the analytic roofline
              supplies the scale and the trees learn only the efficiency (decision D20)
  wave        per-config linear model in wave terms, a simplified WaveTune-style
              baseline (NOT a reproduction of the paper; not extended, since RQ2 was not run
              after the gate failed)

All models predict log(latency) and only their ranking is used.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy.stats import kendalltau
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold, LeaveOneGroupOut

from fp4cost.analysis import (GATE_SET, RQ2_K, RQ2_REGRET, RQ2_ROBUSTNESS_SPLIT, RQ2_SPLIT, RQ4_K_MAX, RQ4_REGRET,
                              RQ4_SHARE, apply_clock_rule, shape_set, static_ranking, with_pipeline)
from fp4cost.features import device_peaks
from fp4cost.reference import GROUP_SIZE

SHAPE_COLS = ["shape_M", "shape_N", "shape_K"]
# What a row's time also depends on besides shape and config (decision D32). A held-out unit in
# evaluate() is one (context, shape): the same shape under two recipes is two units, each with
# its own oracle and static default, never mixed.
CONTEXT_COLS = ["family", "recipe", "pipeline", "l2_mode", "gpu"]   # pipeline: the scale layout (D45)
# Context columns the GBDTs see, as categoricals, so a model trained on pooled recipes can tell
# them apart (a constant column in single-context data is never split on). The GPU is left to the
# roofline features.
CONTEXT_FEATURES = ["family", "recipe", "pipeline", "l2_mode"]


def _shape_cols(df):
    return [c for c in SHAPE_COLS if c in df.columns and df[c].notna().any()]


def _context_cols(df):
    return [c for c in CONTEXT_COLS if c in df.columns]


def _join(df, cols, sep):
    return df[cols].astype(str).agg(sep.join, axis=1) if cols else pd.Series("", index=df.index)


def context_ids(df: pd.DataFrame) -> pd.Series:
    df = with_pipeline(df)  # never pool layout pipelines because a frame lacks the column (D45)
    return _join(df, _context_cols(df), "/")         # "x" would clash with "mxfp4"


def instance_ids(df: pd.DataFrame) -> pd.Series:
    """One id per (context, shape): the unit evaluate() holds out and scores."""
    return context_ids(df) + "|" + _join(df, _shape_cols(df), "x")


def _cfg_cols(df):
    return [c for c in df.columns if c.startswith("cfg_")]


def base_features(df: pd.DataFrame) -> pd.DataFrame:
    """Shape columns as log2; config knobs by type (decision D25).

    Context columns (CONTEXT_FEATURES: family, recipe, L2 mode) are added as categoricals.
    Trees only see the order of a numeric column, so log2 of a knob changes nothing for them;
    what matters is that distinct values stay distinct and that non-ordinal knobs are not given
    an order. Numeric knobs pass through as numbers (0 stays distinct from 1, which log2 of a
    clipped value lost); booleans become 0/1; strings and other non-numeric knobs (e.g. a CUTLASS
    schedule name) become pandas categoricals, which HistGradientBoostingRegressor treats as
    categorical (categorical_features="from_dtype"). An integer-coded knob with no order (an
    algorithm id) must be stored as a string to get the categorical treatment.
    """
    f = np.log2(df[_shape_cols(df)].astype(float).clip(lower=1)).add_prefix("log2_")
    for c in CONTEXT_FEATURES:
        if c in df.columns:
            f[f"ctx_{c}"] = df[c].astype(str).astype("category")
    for c in _cfg_cols(df):
        col = df[c]
        if pd.api.types.is_bool_dtype(col):
            f[c] = col.astype(int)
        elif pd.api.types.is_numeric_dtype(col):
            f[c] = col.astype(float)
        else:
            f[c] = col.astype(str).astype("category")
    return f


def physics_features(df: pd.DataFrame) -> pd.DataFrame:
    f = base_features(df)
    for c in ["G", "waves", "tail_ctas", "bytes", "flops"]:
        if c in df:
            f[f"log2_{c}"] = np.log2(df[c].astype(float).clip(lower=1))
    for c in ["tail_util", "wave_eff", "occ_ctas_per_sm", "n_regs", "shared_bytes"]:
        if c in df:
            f[c] = df[c].astype(float)
    if "bytes" in df and "G" in df:
        f["log2_bytes_per_cta"] = np.log2((df["bytes"] / df["G"].clip(lower=1)).clip(lower=1))
    if "cfg_BLOCK_K" in df and "recipe" in df:
        f["log2_scale_bytes_per_row"] = np.log2(scale_bytes_per_row(df))
    if "bytes" in df and "flops" in df:
        # Trees split one feature at a time, so ratios and maxima of existing columns are new
        # information for them, unlike monotone rescalings of a single column.
        f = f.join(roofline_features(df))
    return f


# Output-tile columns every backend can provide (D42): Triton's BLOCK_* map onto them; a CUTLASS
# or CUDA backend writes its tile shape under the same names (or as cfg_BLOCK_*).
TILE_COLS = {"tile_m": "cfg_BLOCK_M", "tile_n": "cfg_BLOCK_N", "tile_k": "cfg_BLOCK_K"}
COMMON_PHYSICS = ["G", "waves", "tail_ctas", "bytes", "flops"]
COMMON_RATIOS = ["tail_util", "wave_eff", "occ_ctas_per_sm", "n_regs", "shared_bytes", "threads_per_cta"]


def common_features(df: pd.DataFrame, with_backend: bool = False) -> pd.DataFrame:
    """Backend-agnostic features for cross-implementation transfer (RQ5, D42): shape, context,
    output tile (M, N, K), wave/occupancy/resource columns from the compiled kernel, bytes per CTA,
    scale bytes per row and the roofline. No backend-specific knob (GROUP_M, EVICT, LAYOUT, a
    CUTLASS schedule): a model trained on one backend can score any other's configs.
    with_backend adds the backend as a categorical (pooled source + target training)."""
    f = np.log2(df[_shape_cols(df)].astype(float).clip(lower=1)).add_prefix("log2_")
    for c in CONTEXT_FEATURES:
        if c in df.columns:
            f[f"ctx_{c}"] = df[c].astype(str).astype("category")
    for name, cfg_col in TILE_COLS.items():
        col = df[name] if name in df.columns else df[cfg_col] if cfg_col in df.columns else None
        if col is not None:
            f[f"log2_{name}"] = np.log2(col.astype(float).clip(lower=1))
    for c in COMMON_PHYSICS:
        if c in df:
            f[f"log2_{c}"] = np.log2(df[c].astype(float).clip(lower=1))
    for c in COMMON_RATIOS:
        if c in df:
            f[c] = df[c].astype(float)
    if "bytes" in df and "G" in df:
        f["log2_bytes_per_cta"] = np.log2((df["bytes"] / df["G"].clip(lower=1)).clip(lower=1))
    if "log2_tile_k" in f and "recipe" in df:
        group = df["recipe"].astype(str).str.split("-").str[0].map(GROUP_SIZE)
        f["log2_scale_bytes_per_row"] = np.log2((2 ** f["log2_tile_k"] / group).clip(lower=1))
    if "bytes" in df and "flops" in df:
        f = f.join(roofline_features(df))
    if with_backend:
        f["ctx_backend"] = df["backend"].astype(str).astype("category")
    return f


def scale_bytes_per_row(df: pd.DataFrame) -> pd.Series:
    """Bytes of block scales per row that one CTA stores (quantizer) or loads per K step (GEMM):
    BLOCK_K / group, one byte per group for both formats. With the row-major [rows, K/group]
    scale layout these accesses are narrow: 1 byte per row at BLOCK_K = 32 (MXFP4), one full
    32-byte sector only at BLOCK_K = 1024 (decision D30). It depends on the recipe's group size,
    which is not a model input, so it is not redundant with cfg_BLOCK_K when recipes are pooled."""
    group = df["recipe"].astype(str).str.split("-").str[0].map(GROUP_SIZE)
    return (df["cfg_BLOCK_K"].astype(float) / group).clip(lower=1)


def roofline_features(df: pd.DataFrame) -> pd.DataFrame:
    """log2 of the roofline time and of arithmetic intensity relative to the ridge point.

    intensity / ridge is dimensionless (< 1 memory bound, > 1 compute bound), so it means the same
    thing on any GPU. Both are shape-level: they say which regime a shape is in, and the trees use
    that through interactions with the config columns. Memory-only kernels (flops == 0) get just
    the roofline time, which is then bytes / bandwidth.
    """
    gpu = df["gpu"] if "gpu" in df else pd.Series("", index=df.index)
    peaks = pd.DataFrame([device_peaks(g) for g in gpu], index=df.index)
    b = df["bytes"].astype(float).clip(lower=1)
    fl = df["flops"].astype(float)
    t = np.maximum(b / (peaks["dram_gbps"] * 1e3), fl / (peaks["fp4_tflops"] * 1e6))
    out = pd.DataFrame({"log2_roofline_us": np.log2(t.clip(lower=1e-6))}, index=df.index)
    if (fl > 0).any():
        ridge = peaks["fp4_tflops"] * 1e3 / peaks["dram_gbps"]          # flop per byte
        out["log2_ai_over_ridge"] = np.log2((fl / b).clip(lower=1e-6) / ridge)
    return out


def log_roofline_us(df: pd.DataFrame) -> pd.Series:
    return roofline_features(df)["log2_roofline_us"] * math.log(2)


class GBDT:
    """target="time" predicts log(latency); target="eff" predicts log(latency / roofline) and adds
    the roofline back at prediction time. The roofline is the same for every config of a shape, so
    "eff" changes what the trees have to learn, not how a perfect model would rank configs. Trees
    cannot extrapolate past the training range; with "eff" only the efficiency has to stay in range.
    """

    def __init__(self, physics: bool, seed: int = 0, target: str = "time", features: str | None = None,
                 max_iter: int = 400):
        assert target in ("time", "eff")
        assert physics or target == "time", "the efficiency target needs the roofline (physics) columns"
        self.physics, self.target = physics, target
        # features: None = base or physics (from `physics`); "common" = common_features (RQ5, D42)
        assert features in (None, "common")
        self.features = features
        self.m = HistGradientBoostingRegressor(max_iter=max_iter, learning_rate=0.05, max_leaf_nodes=31,
                                               random_state=seed, categorical_features="from_dtype")

    def _x(self, df):
        if self.features == "common":
            return common_features(df)
        return (physics_features if self.physics else base_features)(df)

    def _offset(self, df):
        return log_roofline_us(df).to_numpy() if self.target == "eff" else 0.0

    def fit(self, df):
        self.m.fit(self._x(df), np.log(df["median_us"]).to_numpy() - self._offset(df))
        return self

    def predict(self, df):
        return self.m.predict(self._x(df)) + self._offset(df)


def rel_lstsq(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Least squares on relative error: minimises sum(((x @ c - y) / y)^2). Latencies span ~1000x
    across shapes; plain least squares would fit the largest shapes and ignore the small ones,
    while regret is a ratio.

    The same fit elsewhere depends on whether a library weights squared or plain residuals:
      rescale rows by hand (here)                      x / y[:, None] and y / y, then lstsq
      weights on squared residuals                     1 / y**2
        (sklearn sample_weight with squared loss, statsmodels WLS weights)
      weights on plain residuals                       1 / y
        (np.polyfit w, scipy.optimize.least_squares residual scaling)
      per-point standard deviation                     sigma = y   (scipy.optimize.curve_fit)
    """
    w = 1.0 / y
    return np.linalg.lstsq(x * w[:, None], y * w, rcond=None)[0]


class WaveModel:
    """Per config c: t = a_c + b_c * waves + d_c * waves * work_per_cta, fit on relative error
    (rel_lstsq, decision D24), like the GBDTs, which fit log time.

    work_per_cta = flops/G for GEMM, bytes/G for the memory-bound quantizers.
    Configs seen on fewer than 3 training shapes fall back to a pooled fit.
    """

    def _design(self, df):
        work = (df["flops"] if df["flops"].astype(float).sum() > 0 else df["bytes"]).astype(float)
        wpc = work / df["G"].clip(lower=1)
        w = df["waves"].astype(float)
        return np.column_stack([np.ones(len(df)), w, w * wpc / 1e6])

    def fit(self, df):
        self.coef = {}
        x, y = self._design(df), df["median_us"].to_numpy()
        self.pooled = rel_lstsq(x, y)
        for cfg, idx in df.groupby("config").indices.items():
            if len(idx) >= 3:
                self.coef[cfg] = rel_lstsq(x[idx], y[idx])
        return self

    def predict(self, df):
        x = self._design(df)
        coefs = np.stack([self.coef.get(c, self.pooled) for c in df["config"]])
        return np.log(np.clip((x * coefs).sum(1), 1e-3, None))


def static_order(train: pd.DataFrame) -> list[str]:
    """Static-default candidates from the training shapes, with the same rule as the gate
    (analysis.static_ranking): most widely legal first, then lowest geo-mean time/oracle.
    train must hold one context (evaluate() calls it per context)."""
    if context_ids(train).nunique() > 1:
        raise ValueError("static_order() is per context (family, recipe, l2_mode, gpu); got several")
    t = train.pivot_table(index=_shape_cols(train), columns="config", values="median_us", aggfunc="min")
    return static_ranking(t.div(t.min(axis=1), axis=0))


def _halves(df: pd.DataFrame) -> bool:
    cols = {"median_a_us", "median_b_us"}
    return cols <= set(df.columns) and df[list(cols)].notna().all().all()


def picked_regret(t_sel: np.ndarray, t_score: np.ndarray, measured: np.ndarray) -> float:
    """Regret of keeping the fastest of the `measured` configs (indices), chosen on t_sel and
    scored on t_score, against the oracle chosen and scored the same way."""
    if len(measured) == 0:
        return np.nan
    oracle = t_score[np.argmin(t_sel)]
    chosen = measured[np.argmin(t_sel[measured])]
    return t_score[chosen] / oracle - 1


SPLITS = ("shape", "projection")


def cv_groups(df: pd.DataFrame, split: str) -> pd.Series:
    """Group label per row for cross-validation.

    Groups are shape-level, not per context: a held-out shape is held out under every recipe
    (and family, L2 mode, GPU) at once, so no context leaks that shape's timings into training.

    shape:      one group per (M, N, K). A held-out shape usually has neighbours with the same
                N, K and another M in training, so this mostly tests interpolation in M: a new
                batch size for a layer the model has seen.
    projection: one group per weight matrix, (N, K) for GEMM; every M of a projection is held
                out together, and so are wave-boundary shapes with the same (N, K). Tests a
                layer the model has never seen. Quantizers group by K, which leaves few groups.
    """
    if split == "shape":
        return df[_shape_cols(df)].astype(str).agg("x".join, axis=1)
    if split == "projection":
        cols = [c for c in ("shape_N", "shape_K") if c in df.columns and df[c].notna().any()]
        return df[cols].astype(str).agg("x".join, axis=1)
    raise ValueError(f"split must be one of {SPLITS}, got {split!r}")


def evaluate(df: pd.DataFrame, budgets=(1, 2, 4, 8, 16), folds: int = 5, seed: int = 0,
             within: float = RQ2_REGRET, splits=(RQ2_SPLIT, RQ2_ROBUSTNESS_SPLIT), per_shape: bool = False,
             verbose: bool = True, score_set: str | None = GATE_SET):
    """Cross-validated config selection on held-out shapes, once per split in `splits`
    (decision D23). The RQ2 split ("shape": GroupKFold over (M, N, K) with `folds`) decides the
    verdict; the robustness split ("projection": one (N, K) held out at a time) is reported right
    under it and never changes the verdict. See cv_groups.

    The held-out unit is one (context, shape), context = family, recipe, L2 mode, GPU (decision
    D32): pooled data is scored per unit, with each context's own oracle and static default, and
    n_shapes counts units. Models train on every context.

    Returns one table, primary split first, with one row per (split, method, k): mean/median/p90
    regret, the share of held-out shapes with regret <= `within` (share_within; the threshold is
    kept in the `within` column), tau, `split`, and `role` ("primary" or "robustness").
    noise_guarded says whether split-half medians were used. verbose prints both tables.

    A method has no pick on a shape when none of its configs is ok there; only `static` can hit
    this, since the learned methods and random choose among the shape's ok rows. As in RQ3 (D7)
    that is a separate outcome: n_illegal / share_illegal count it, the regret columns cover the
    shapes with a pick, and share_within counts it as a miss (over all n_shapes). static_fb is
    static with the fallback down the training ranking.

    Scoring (decision D40): models train on every shape, but the table's columns are computed
    on the held-out shapes of `score_set` only (the Llama set by default, as for the gate, D35).
    The other shapes are reported on the side (n_shapes_other, share_within_other,
    regret_median_other); `scored_on` says which set the main columns cover. With
    score_set=None, or no shape_source column, every shape is scored.

    The `random` baseline draws one random order per shape and measures its first k configs,
    so its picks are nested across k like the models' (D40): share_within never falls as k grows.
    Use budgets=RQ4_BUDGETS (every k from 1 to RQ4_K_MAX) for measurements_to_within.

    per_shape=True also returns the per-shape records (with split and CV group), for breakdowns
    such as regret per held-out projection."""
    if "backend" in df.columns and df["backend"].nunique() > 1:
        raise ValueError(f"evaluate() is per backend; got {sorted(df['backend'].unique())}")
    for sp in splits:
        if sp not in SPLITS:
            raise ValueError(f"split must be one of {SPLITS}, got {sp!r}")
    df = with_pipeline(apply_clock_rule(df))
    df = df[df["status"] == "ok"].reset_index(drop=True)
    splits = sorted(splits, key=lambda sp: sp != RQ2_SPLIT)       # primary first
    tables, records = [], []
    for sp in splits:
        if sp != RQ2_SPLIT and cv_groups(df, sp).nunique() < 2:
            if verbose:
                print(f"Robustness check, split={sp!r}: skipped, fewer than 2 groups")
            continue
        out, r = _evaluate_split(df, sp, budgets, folds, seed, within, score_set)
        role = "primary" if sp == RQ2_SPLIT else "robustness"
        out["role"], r["role"] = role, role
        tables.append(out)
        records.append(r)
    out = pd.concat(tables, ignore_index=True)
    if verbose:
        print(format_evaluation(out))
    return (out, pd.concat(records, ignore_index=True)) if per_shape else out


def format_evaluation(ev: pd.DataFrame) -> str:
    """The evaluation as text: the RQ2 split's table, then each robustness split right under it."""
    cols = ["method", "k", "n_shapes", "share_illegal", "regret_mean", "regret_median", "regret_p90",
            "share_within", "tau_mean", "n_shapes_other", "share_within_other"]
    parts = []
    for (sp, role), t in ev.groupby(["split", "role"], sort=False):
        head = (f"RQ2 evaluation, split={sp!r} (decides the verdict)" if role == "primary"
                else f"Robustness check, split={sp!r} (reported only, not part of the verdict)")
        scored = f", scored on {t['scored_on'].iloc[0]!r} shapes (*_other: the rest, reported only)" \
            if "scored_on" in t.columns else ""
        parts.append(f"{head}; within={t['within'].iloc[0]}, noise_guarded={bool(t['noise_guarded'].iloc[0])}{scored}")
        parts.append(t[[c for c in cols if c in t.columns]].to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    return "\n\n".join(parts)


def _evaluate_split(df, split, budgets, folds, seed, within, score_set=GATE_SET):
    guarded = _halves(df)
    sel_col, score_col = ("median_a_us", "median_b_us") if guarded else ("median_us", "median_us")
    inst_id, ctx_id = instance_ids(df), context_ids(df)
    groups = cv_groups(df, split)
    splitter = GroupKFold(n_splits=folds) if split == "shape" else LeaveOneGroupOut()
    rng = np.random.default_rng(seed)
    records = []

    for train_idx, test_idx in splitter.split(df, groups=groups):
        train, test = df.iloc[train_idx], df.iloc[test_idx].copy()
        train_ctx = ctx_id.iloc[train_idx]
        orders = {c: static_order(train[train_ctx == c]) if (train_ctx == c).any() else []
                  for c in ctx_id.iloc[test_idx].unique()}
        models = {"gbdt": GBDT(False, seed).fit(train), "gbdt_phys": GBDT(True, seed).fit(train),
                  "gbdt_eff": GBDT(True, seed, target="eff").fit(train),
                  "wave": WaveModel().fit(train)}
        preds = {name: pd.Series(m.predict(test), index=test.index) for name, m in models.items()}

        for sid, g in test.groupby(inst_id.iloc[test_idx].values):
            order = orders[ctx_id.loc[g.index[0]]]
            static = order[0] if order else None
            times = g["median_us"].to_numpy()
            t_sel, t_score = g[sel_col].to_numpy(), g[score_col].to_numpy()
            cfgs = g["config"].to_numpy()
            assert len(set(cfgs)) == len(cfgs), f"{sid}: a config appears twice in one (context, shape)"
            st_idx = np.flatnonzero(cfgs == static)[:1]
            ok_here = set(cfgs)
            fb = next((c for c in order if c in ok_here), None)
            fb_idx = np.flatnonzero(cfgs == fb)[:1]
            perm = rng.permutation(len(times))       # one random order per shape: nested picks (D40)
            ranked = {}
            for name, p in preds.items():
                p_g = p.loc[g.index].to_numpy()
                ranked[name] = (np.argsort(p_g, kind="stable"),
                                kendalltau(p_g, times).statistic if len(times) > 2 else np.nan)
            for k in budgets:
                records.append({"method": "static", "k": k, "shape": sid,
                                "regret": picked_regret(t_sel, t_score, st_idx), "tau": np.nan})
                records.append({"method": "static_fb", "k": k, "shape": sid,
                                "regret": picked_regret(t_sel, t_score, fb_idx), "tau": np.nan})
                records.append({"method": "random", "k": k, "shape": sid,
                                "regret": picked_regret(t_sel, t_score, perm[:k]), "tau": np.nan})
                for name, (order_g, tau) in ranked.items():
                    records.append({"method": name, "k": k, "shape": sid,
                                    "regret": picked_regret(t_sel, t_score, order_g[:k]), "tau": tau})

    r = pd.DataFrame(records)
    r["group"] = r["shape"].map(dict(zip(inst_id, groups)))
    r["context"] = r["shape"].map(dict(zip(inst_id, ctx_id)))
    if score_set is not None and "shape_source" in df.columns:
        r["shape_set"] = r["shape"].map(dict(zip(inst_id, df["shape_source"].map(shape_set))))
        scored_on = score_set
    else:
        r["shape_set"] = "all"
        scored_on = "all"
    r["scored"] = r["shape_set"] == scored_on
    if not r["scored"].any():
        raise ValueError(f"no held-out shape is in the scored set {scored_on!r}")
    out = r[r["scored"]].groupby(["method", "k"]).agg(
        n_shapes=("regret", "size"),
        n_illegal=("regret", lambda s: int(s.isna().sum())),
        regret_mean=("regret", "mean"),
        regret_median=("regret", "median"),
        regret_p90=("regret", lambda s: s.quantile(0.9)),
        share_within=("regret", lambda s: (s <= within).mean()),
        tau_mean=("tau", "mean"),
    ).reset_index()
    out.insert(out.columns.get_loc("regret_mean"), "share_illegal", out["n_illegal"] / out["n_shapes"])
    out.insert(out.columns.get_loc("share_within"), "within", within)
    # the shapes outside the scored set (stress shapes): reported on the side, never in a verdict
    other = r[~r["scored"]].groupby(["method", "k"]).agg(
        n_shapes_other=("regret", "size"),
        share_within_other=("regret", lambda s: (s <= within).mean()),
        regret_median_other=("regret", "median"),
    ).reset_index()
    out = out.merge(other, on=["method", "k"], how="left")
    out["n_shapes_other"] = out["n_shapes_other"].fillna(0).astype(int)
    out["scored_on"] = scored_on
    out["noise_guarded"] = guarded
    out["split"] = split
    r["split"] = split
    return out, r


RQ4_BUDGETS = tuple(range(1, RQ4_K_MAX + 1))


# --------------------------------------------------------------------------- #
# Transfer with calibration shapes (RQ4 across GPUs, RQ5 across backends; decision D42)
# --------------------------------------------------------------------------- #
TRANSFER_METHODS = {"gbdt_phys": "time", "gbdt_eff": "eff"}

# D47: the low-capacity residual reported next to the GBDT residual (which decides). Config-level
# common features only (a shape-level term is constant within a shape and changes no ranking),
# plus their products with log2_ai_over_ridge: how a config effect differs between memory- and
# compute-bound shapes. Standardised on the calibration rows; alpha fixed before any data.
RIDGE_CONFIG_FEATURES = ["log2_tile_m", "log2_tile_n", "log2_tile_k", "log2_G", "log2_waves", "log2_tail_ctas",
                         "tail_util", "wave_eff", "occ_ctas_per_sm", "n_regs", "shared_bytes", "threads_per_cta",
                         "log2_bytes_per_cta", "log2_scale_bytes_per_row"]
RIDGE_ALPHA = 1.0
# The two arms per transfer method; the first pair decides RQ4/RQ5 (D47: GBDT primary).
RESIDUAL_ARMS = {"gbdt": ("transfer", "scratch"), "ridge": ("transfer_ridge", "scratch_ridge")}


def ridge_design(df: pd.DataFrame) -> pd.DataFrame:
    """The ridge's inputs (D47): config-level common features and their interactions with
    log2_ai_over_ridge (absent for memory-only kernels)."""
    f = common_features(df)
    x = f[[c for c in RIDGE_CONFIG_FEATURES if c in f.columns]].astype(float)
    if "log2_ai_over_ridge" in f.columns:
        ai = f["log2_ai_over_ridge"].astype(float)
        x = x.join(x.mul(ai, axis=0).add_suffix("_x_ai")).assign(log2_ai_over_ridge=ai)
    return x


class RidgeResidual:
    """Standardised ridge on ridge_design(), alpha = RIDGE_ALPHA. Missing values take the
    calibration median; a column constant on the calibration rows (e.g. AI with one shape)
    contributes nothing."""

    def fit(self, df, y):
        x = ridge_design(df)
        self.cols = list(x.columns)
        self.med = x.median()
        x = x.fillna(self.med)
        self.mu, sd = x.mean(), x.std(ddof=0)
        self.sd = sd.where(sd > 0, np.inf)              # constant column -> 0 after scaling
        z = ((x - self.mu) / self.sd).to_numpy()
        self.y0 = float(np.mean(y))
        a = z.T @ z + RIDGE_ALPHA * np.eye(z.shape[1])
        self.w = np.linalg.solve(a, z.T @ (np.asarray(y) - self.y0))
        return self

    def predict(self, df):
        x = ridge_design(df).reindex(columns=self.cols).fillna(self.med)
        return ((x - self.mu) / self.sd).to_numpy() @ self.w + self.y0


def phase_of_m(m) -> np.ndarray:
    """decode (M <= RQ5_DECODE_MAX_M) or prefill, per row (D47 phase gating; RQ5's definition)."""
    from fp4cost.analysis import RQ5_DECODE_MAX_M
    return np.where(np.asarray(m, dtype=float) <= RQ5_DECODE_MAX_M, "decode", "prefill")


def _key(df):
    return df[_shape_cols(df)].astype(str).agg("x".join, axis=1)


def evaluate_transfer(source: pd.DataFrame, target: pd.DataFrame, n_cal=None, budgets=(1, 2, 3, 4),
                      folds: int = 5, seeds: int = 10, seed: int = 0, within: float = RQ2_REGRET,
                      score_set: str | None = GATE_SET, source_includes_test: bool = False,
                      calib_iter: int = 100, verbose: bool = False) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Transfer from `source` (another backend or GPU) to `target`, with N_cal calibration shapes.

    The target's shapes are split with GroupKFold (one group per shape). Per fold:
      * the source model (common_features, so it can score any backend's configs) is fit once on
        the source data, without the fold's test shapes unless source_includes_test;
      * for each N_cal in n_cal and each of `seeds` random draws, N_cal shapes are drawn from the
        fold's training shapes and fully swept (every target config) as calibration data:
          transfer = source model + a residual GBDT fit on the calibration rows
                     (N_cal = 0: the source model alone, zero-shot);
          scratch  = a GBDT of the same kind fit on the calibration rows only (N_cal >= 1);
          transfer_ridge / scratch_ridge = the same with RidgeResidual (D47), reported only;
          phase gating (D47): a residual is added only on test shapes in a phase (decode M <= 64 /
                     prefill) some calibration shape is in; the others keep the zero-shot
                     prediction. share_residual in the table says how many got it.
          static   = the calibration shapes' static default (N_cal >= 1);
          random   = the first k of one random order per test shape (independent of N_cal);
      * every test shape is scored at each selection budget k (nested picks, as evaluate()).
    Scored shapes: the Llama set by default (as evaluate(), D40).

    Returns (table, records). table: one row per (method, arm, n_cal, k) with share_within
    averaged over seeds (share_within; min and max over seeds alongside) and regret median/p90 over
    every (seed, shape). records: one row per (method, arm, n_cal, seed, k, shape).
    """
    src = with_pipeline(apply_clock_rule(source))
    tgt = with_pipeline(apply_clock_rule(target))
    tgt = tgt[tgt["status"] == "ok"].reset_index(drop=True)
    # D45: the source model is trained in the target's layout pipeline (a CUTLASS GEMM reads swz)
    src = src[(src["status"] == "ok") & src["pipeline"].isin(set(tgt["pipeline"]))].reset_index(drop=True)
    if src.empty:
        raise ValueError(f"the source has no rows in the target's pipeline {sorted(set(tgt['pipeline']))}")
    if context_ids(tgt).nunique() != 1:
        raise ValueError("evaluate_transfer() takes one target context; split by recipe first")
    guarded = _halves(tgt)
    sel_col, score_col = ("median_a_us", "median_b_us") if guarded else ("median_us", "median_us")
    tkey, skey = _key(tgt), _key(src)
    shapes = tkey.unique()
    max_train = len(shapes) - -(-len(shapes) // folds)
    n_cal = list(range(0, max_train + 1)) if n_cal is None else sorted(set(n_cal))
    if max(n_cal) > max_train:
        raise ValueError(f"n_cal up to {max(n_cal)} but a training fold has only {max_train} shapes")
    sset = (tgt["shape_source"].map(shape_set) if (score_set is not None and "shape_source" in tgt.columns)
            else pd.Series("all", index=tgt.index))
    scored_on = score_set if (score_set is not None and "shape_source" in tgt.columns) else "all"
    rng = np.random.default_rng(seed)
    recs = []
    splitter = GroupKFold(n_splits=folds)
    for fi, (tr_idx, te_idx) in enumerate(splitter.split(tgt, groups=tkey)):
        train_shapes = tkey.iloc[tr_idx].unique()
        test = tgt.iloc[te_idx]
        test_shapes = set(test.index.map(tkey))
        s_fit = src if source_includes_test else src[~skey.isin(test_shapes)]
        base = {m: GBDT(True, seed, target=t, features="common").fit(s_fit) for m, t in TRANSFER_METHODS.items()}
        base_test = {m: pd.Series(b.predict(test), index=test.index) for m, b in base.items()}
        test_phase = phase_of_m(test["shape_M"])
        groups = list(test.groupby(test.index.map(tkey)))
        perms = {sid: rng.permutation(len(g)) for sid, g in groups}
        for n in n_cal:
            for sd in range(seeds if n > 0 else 1):
                cal_shapes = rng.choice(train_shapes, size=n, replace=False) if n else []
                cal = tgt[tkey.isin(set(cal_shapes))]
                preds = {}
                # D47 phase gating: the residual is added only on test shapes in a phase (decode /
                # prefill) the calibration shapes cover; elsewhere the zero-shot prediction stands.
                gate = (np.isin(test_phase, np.unique(phase_of_m(cal["shape_M"]))) if n
                        else np.zeros(len(test), bool))
                for m, t in TRANSFER_METHODS.items():
                    p = base_test[m]
                    preds[(m, "transfer")] = p
                    if n:
                        log_t = np.log(cal["median_us"].to_numpy())
                        resid = log_t - base[m].predict(cal)
                        r = HistGradientBoostingRegressor(max_iter=calib_iter, learning_rate=0.05, max_leaf_nodes=15,
                                                          random_state=seed, categorical_features="from_dtype")
                        r.fit(common_features(cal), resid)
                        preds[(m, "transfer")] = p + np.where(gate, r.predict(common_features(test)), 0.0)
                        rr = RidgeResidual().fit(cal, resid)
                        preds[(m, "transfer_ridge")] = p + np.where(gate, rr.predict(test), 0.0)
                        sc = GBDT(True, seed, target=t, features="common", max_iter=calib_iter).fit(cal)
                        preds[(m, "scratch")] = pd.Series(sc.predict(test), index=test.index)
                        off_c = log_roofline_us(cal).to_numpy() if t == "eff" else 0.0
                        off_t = log_roofline_us(test).to_numpy() if t == "eff" else 0.0
                        rs = RidgeResidual().fit(cal, log_t - off_c)
                        preds[(m, "scratch_ridge")] = pd.Series(rs.predict(test) + off_t, index=test.index)
                    else:  # N_cal = 0: zero-shot, the same for both residual kinds
                        preds[(m, "transfer_ridge")] = p
                gated = pd.Series(gate, index=test.index)
                order = static_order(cal) if n else []
                for sid, g in groups:
                    t_sel, t_score = g[sel_col].to_numpy(), g[score_col].to_numpy()
                    cfgs = g["config"].to_numpy()
                    fb = next((c for c in order if c in set(cfgs)), None)
                    st_idx = np.flatnonzero(cfgs == fb)[:1]
                    ranked = {k2: np.argsort(v.loc[g.index].to_numpy(), kind="stable") for k2, v in preds.items()}
                    for k in budgets:
                        base_rec = {"n_cal": n, "seed": sd, "k": k, "shape": sid, "fold": fi,
                                    "shape_set": sset.loc[g.index[0]]}
                        recs.append({**base_rec, "method": "random", "arm": "baseline",
                                     "regret": picked_regret(t_sel, t_score, perms[sid][:k])})
                        if n:
                            recs.append({**base_rec, "method": "static", "arm": "baseline",
                                         "regret": picked_regret(t_sel, t_score, st_idx)})
                        applied = bool(gated.loc[g.index[0]])
                        for (m, arm), rk in ranked.items():
                            recs.append({**base_rec, "method": m, "arm": arm,
                                         "regret": picked_regret(t_sel, t_score, rk[:k]),
                                         "residual_applied": applied if arm.startswith("transfer") else np.nan})
        if verbose:
            print(f"fold {fi + 1}/{folds} done")
    r = pd.DataFrame(recs)
    r["scored"] = r["shape_set"] == scored_on
    keys = ["method", "arm", "n_cal", "k"]
    per_seed = (r[r["scored"]].groupby(keys + ["seed"])["regret"]
                .agg(share=lambda v: (v <= within).mean()).reset_index())
    out = per_seed.groupby(keys)["share"].agg(share_within="mean", share_min="min", share_max="max").reset_index()
    reg = r[r["scored"]].groupby(keys)["regret"].agg(
        regret_median="median", regret_p90=lambda v: v.quantile(0.9),
        n_shapes=lambda v: int(v.size)).reset_index()
    out = out.merge(reg, on=keys)
    # D47: share of scored test shapes that got the residual (phase gating); NaN for other arms
    res = r[r["scored"]].groupby(keys)["residual_applied"].mean().rename("share_residual").reset_index()
    out = out.merge(res, on=keys, how="left")
    out["within"], out["scored_on"], out["noise_guarded"] = within, scored_on, guarded
    out["n_cal_max"] = max_train
    return out, r


def calibration_to_within(ev: pd.DataFrame, share: float = RQ4_SHARE, k_max: int = RQ2_K) -> pd.DataFrame:
    """Per (method, arm): the smallest N_cal at which the seed-averaged share of scored shapes within
    the threshold, at the best k <= k_max, is >= share (inf if none). The verdict input of RQ4 and
    RQ5 (D42), with the shares of random-at-k and of the static default at that N_cal, which
    transfer must also beat."""
    e = ev[ev["k"] <= k_max]
    best = e.groupby(["method", "arm", "n_cal"])["share_within"].max().reset_index()
    rnd = best[best["method"] == "random"].set_index("n_cal")["share_within"]
    stc = best[best["method"] == "static"].set_index("n_cal")["share_within"]
    rows = []
    for (m, arm), g in best[best["arm"] != "baseline"].groupby(["method", "arm"]):
        g = g.sort_values("n_cal")
        hit = g[g["share_within"] >= share]
        n = float(hit["n_cal"].iloc[0]) if len(hit) else math.inf
        at = hit.iloc[0] if len(hit) else None
        rows.append({"method": m, "arm": arm, "n_cal": n,
                     "share_at_n": at["share_within"] if at is not None else math.nan,
                     "random_share": float(rnd.max()) if len(rnd) else math.nan,
                     "static_share_at_n": float(stc.get(int(n), math.nan)) if at is not None else math.nan})
    out = pd.DataFrame(rows)
    out["n_cal_max"] = int(ev["n_cal_max"].iloc[0])
    return out


def transfer_result(ev: pd.DataFrame, method: str, share: float = RQ4_SHARE, k_max: int = RQ2_K,
                    residual: str = "gbdt") -> dict:
    """transfer_verdict for one method from evaluate_transfer() output. A transfer that reaches the
    criterion but does not beat both random-at-k and the static default (at its N_cal; static has
    no N_cal = 0 point) counts as not reached. residual="gbdt" (the transfer/scratch arms) is the
    RQ4/RQ5 verdict (D47); residual="ridge" gives the same result for the ridge pair, reported
    alongside to tell overfitting at small N_cal from a lack of transfer."""
    from fp4cost.analysis import transfer_verdict
    arm_t, arm_s = RESIDUAL_ARMS[residual]
    c = calibration_to_within(ev, share, k_max).set_index(["method", "arm"])
    t, sc = c.loc[(method, arm_t)], c.loc[(method, arm_s)]
    n_t = t["n_cal"]
    beats = (not math.isinf(n_t) and t["share_at_n"] > t["random_share"]
             and (math.isnan(t["static_share_at_n"]) or t["share_at_n"] > t["static_share_at_n"]))
    if not math.isinf(n_t) and not beats:
        n_t = math.inf
    verdict = transfer_verdict(n_t, sc["n_cal"], int(c["n_cal_max"].iloc[0]))
    return {"method": method, "residual": residual, "decides": residual == "gbdt",
            "n_cal_transfer": t["n_cal"], "n_cal_scratch": sc["n_cal"],
            "beats_baselines": bool(beats), "verdict": verdict, "n_cal_max": int(c["n_cal_max"].iloc[0])}


def measurements_to_within(df_eval: pd.DataFrame, target: float = RQ4_REGRET, share: float = RQ4_SHARE,
                           split: str = RQ2_SPLIT) -> pd.DataFrame:
    """A diagnostic since D42 (the RQ4/RQ5 verdict runs over calibration shapes: calibration_to_within).
    Per method, the smallest budget k at which at least `share` of the scored held-out shapes
    have regret <= `target` (decision D40: the same criterion as RQ2), inf if no k in the grid
    reaches it. evaluate() must have run with within=target on every k from 1 to RQ4_K_MAX
    (budgets=RQ4_BUDGETS): a coarse grid can't resolve the ratio rq4_verdict tests.

    Diagnostics on the side, never part of the verdict: k_median, the smallest k at which the
    median regret is <= target (the old definition), and the median and p90 regret at k."""
    ev = df_eval[df_eval["split"] == split] if "split" in df_eval.columns else df_eval
    if ev.empty:
        raise ValueError(f"evaluate() output has no rows for split {split!r}")
    if not (ev["within"] == target).all():
        raise ValueError(f"evaluate() was run with within={sorted(ev['within'].unique())}, not target={target}")
    for m, g in ev.groupby("method"):
        missing = sorted(set(RQ4_BUDGETS) - set(g["k"]))
        if missing:
            raise ValueError(f"{m}: evaluate() did not run k = {missing[:5]}{'...' if len(missing) > 5 else ''}; "
                             f"use budgets=RQ4_BUDGETS")
    ev = ev[ev["k"] <= RQ4_K_MAX]
    rows = []
    for m, g in ev.sort_values("k").groupby("method", sort=False):
        hit = g[g["share_within"] >= share]
        k = float(hit["k"].iloc[0]) if len(hit) else math.inf
        med = g[g["regret_median"] <= target]
        at = hit.iloc[0] if len(hit) else None
        rows.append({"method": m, "k": k,
                     "k_median": float(med["k"].iloc[0]) if len(med) else math.inf,
                     "regret_median_at_k": at["regret_median"] if at is not None else math.nan,
                     "regret_p90_at_k": at["regret_p90"] if at is not None else math.nan})
    return pd.DataFrame(rows)
