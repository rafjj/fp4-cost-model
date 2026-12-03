"""Analysis + model pipeline on the toy simulator (CPU only, no Triton launches)."""

import math

import numpy as np
import pandas as pd
import pytest

from fp4cost.analysis import legality_table, spread_table
from fp4cost.models import evaluate
from fp4cost.synthetic import synthetic_gemm_sweep


def test_gate_detects_large_spread():
    # two shapes, two configs; each config is 2x slower on the other's shape
    rows = []
    for (m, cfg, t) in [(128, "a", 10.0), (128, "b", 20.0), (4096, "a", 200.0), (4096, "b", 100.0),
                        (8192, "a", 400.0), (8192, "b", 200.0)]:
        rows.append({"family": "gemm", "recipe": "mxfp4-rn", "regime": "dram", "shape_M": m, "shape_N": 1024,
                     "shape_K": 4096, "config": cfg, "status": "ok", "median_us": t})
    s = spread_table(pd.DataFrame(rows)).iloc[0]
    assert s["static_config"] == "b"  # wins 2 of 3 shapes, geo-mean ratio 2^(1/3) vs 2^(2/3)
    assert s["speedup_median"] == 1.0 and s["speedup_max"] == 2.0
    assert s["gate_pass"]  # p90 = 1.8 >= 1.5


def test_illegal_configs_are_excluded_from_static_default():
    rows = [
        {"family": "quant", "recipe": "r", "regime": "dram", "shape_M": 1, "shape_K": 1, "config": "fast",
         "status": "compile_error", "median_us": None},
        {"family": "quant", "recipe": "r", "regime": "dram", "shape_M": 1, "shape_K": 1, "config": "slow",
         "status": "ok", "median_us": 5.0},
        {"family": "quant", "recipe": "r", "regime": "dram", "shape_M": 2, "shape_K": 1, "config": "fast",
         "status": "ok", "median_us": 1.0},
        {"family": "quant", "recipe": "r", "regime": "dram", "shape_M": 2, "shape_K": 1, "config": "slow",
         "status": "ok", "median_us": 5.0},
    ]
    df = pd.DataFrame(rows)
    assert spread_table(df).iloc[0]["static_config"] == "slow"
    assert legality_table(df)["compile_error"].sum() == 1


def test_models_beat_random_on_toy_data():
    df = synthetic_gemm_sweep(n_configs=25, seed=1)
    ev = evaluate(df, budgets=(4,), folds=3, splits=("shape",)).set_index("method")
    assert ev.loc["gbdt_phys", "regret_mean"] < ev.loc["random", "regret_mean"]
    assert ev.loc["wave", "regret_mean"] < ev.loc["random", "regret_mean"]
    assert ev.loc["gbdt_eff", "regret_mean"] < ev.loc["random", "regret_mean"]


def test_gbdt_eff_adds_roofline_back():
    from fp4cost.models import GBDT, log_roofline_us

    df = synthetic_gemm_sweep(n_configs=10, seed=0)
    m = GBDT(True, target="eff").fit(df)
    # residual target is near zero on average; predictions come back on the log-time scale
    resid = m.m.predict(m._x(df))
    assert np.allclose(m.predict(df), resid + log_roofline_us(df).to_numpy())
    assert abs(np.mean(m.predict(df) - np.log(df["median_us"]))) < 0.05


def _row(m, cfg, t, source="llama8b_qkv", recipe="mxfp4-rn", a=None, b=None):
    r = {"family": "gemm", "recipe": recipe, "regime": "dram", "shape_M": m, "shape_N": 1024, "shape_K": 4096,
         "shape_source": source, "config": cfg, "status": "ok", "median_us": t}
    if a is not None:
        r.update(median_a_us=a, median_b_us=b)
    return r


def test_gate_counts_only_llama_shapes():
    rows = []
    for m in (128, 256, 512):  # llama shapes: config choice doesn't matter
        rows += [_row(m, "a", 10.0), _row(m, "b", 10.5)]
    for m, (ta, tb) in [(1000, (30.0, 10.0)), (2000, (10.0, 30.0)), (3000, (30.0, 10.0))]:
        # wave-boundary shapes: the best config flips, 3x apart
        rows += [_row(m, "a", ta, "wave_boundary"), _row(m, "b", tb, "wave_boundary")]
    t = spread_table(pd.DataFrame(rows)).set_index("shape_set")
    assert not t.loc["llama", "gate_pass"]
    assert t.loc["stress", "gate_pass"] is None  # reported, but never gates
    assert t.loc["stress", "speedup_max"] == 3.0  # big spread here would have passed the gate


def test_noise_guard_removes_spread_from_noise():
    # Two configs with identical true speed; noise makes a different one "fastest" per shape.
    # Naively the static default loses 1.25x on half the shapes; choosing on half A and scoring on half B removes it.
    rows = []
    for m, fast in [(128, "a"), (256, "b"), (512, "a"), (1024, "b")]:
        for cfg in ("a", "b"):
            lucky = cfg == fast
            rows.append(_row(m, cfg, 8.0 if lucky else 10.0, a=8.0 if lucky else 10.0, b=10.0 if lucky else 8.0))
    s = spread_table(pd.DataFrame(rows)).iloc[0]
    assert s["noise_guarded"]
    assert s["speedup_p90_naive"] > 1.2  # naive: static loses 1.25x on half the shapes
    assert s["speedup_median"] <= 1.0 and not s["gate_pass"]


def test_summary_split_halves():
    from fp4cost.harness.timing import Summary
    s = Summary.of([1.0, 10.0, 2.0, 20.0, 3.0, 30.0])
    assert (s.median_a_us, s.median_b_us) == (2.0, 20.0)


def test_rq3_detects_recipe_dependent_best_config():
    from fp4cost.analysis import rq3_table
    rows = []
    for m in (128, 256, 512):
        rows += [_row(m, "a", 10.0, recipe="mxfp4-rn"), _row(m, "b", 20.0, recipe="mxfp4-rn"),
                 _row(m, "a", 20.0, recipe="nvfp4-rn"), _row(m, "b", 10.0, recipe="nvfp4-rn")]
    t = rq3_table(pd.DataFrame(rows))
    assert len(t) == 2 and t["recipe_matters"].all() and (t["share_slower"] == 1.0).all()


def test_rq2_and_rq4_verdicts():
    from fp4cost.analysis import rq2_verdict, rq4_verdict
    ev = pd.DataFrame({"method": ["m", "m", "r", "r"], "k": [2, 8, 4, 4], "within": 0.05,
                       "share_within": [0.85, 0.99, 0.5, 0.95],
                       "split": ["shape", "shape", "shape", "projection"]})
    v = rq2_verdict(ev).set_index("method")
    assert v.loc["m", "success"] and not v.loc["r", "success"]  # k=8 doesn't count, k=2 does
    assert v.loc["r", "best_share_within_projection"] == 0.95  # reported, but does not flip the verdict
    with pytest.raises(ValueError):
        rq2_verdict(ev.assign(within=0.10))  # evaluated at a different threshold than RQ2_REGRET
    assert rq4_verdict(4, 8) == "pass" and rq4_verdict(5, 8) == "fail"


def test_evaluate_share_within_follows_threshold():
    from fp4cost.models import evaluate
    from fp4cost.synthetic import synthetic_gemm_sweep
    df = synthetic_gemm_sweep()
    loose, tight = (evaluate(df, budgets=(1,), within=w, splits=("shape",)) for w in (0.5, 0.0))
    assert (loose["within"] == 0.5).all() and (loose["share_within"] >= tight["share_within"]).all()


def test_rq3_illegal_is_separate_outcome_with_fallback():
    from fp4cost.analysis import rq3_detail, rq3_table
    rows = []
    for m in (128, 256, 512):  # mxfp4's best "a" is illegal under nvfp4; nvfp4's next best is "b"
        rows += [_row(m, "a", 10.0, recipe="mxfp4-rn"), _row(m, "b", 11.0, recipe="mxfp4-rn"),
                 _row(m, "b", 10.0, recipe="nvfp4-rn"), _row(m, "c", 9.0, recipe="nvfp4-rn")]
    rows += [_row(1024, "a", 10.0, recipe="mxfp4-rn"), _row(1024, "a", 10.0, recipe="nvfp4-rn"),
             _row(1024, "c", 10.2, recipe="nvfp4-rn")]  # one shape where "a" is legal and fine
    d = rq3_detail(pd.DataFrame(rows))
    ill = d[(d["src"] == "mxfp4-rn") & ~d["legal_under_dst"]]
    assert len(ill) == 3 and (ill["fallback_config"] == "b").all()
    assert (ill["src_cfg_us_src"] == 10.0).all() and ill["fallback_slowdown"].round(3).eq(0.111).all()
    t = rq3_table(pd.DataFrame(rows)).set_index("src")
    r = t.loc["mxfp4-rn"]
    assert r["n_illegal"] == 3 and r["share_illegal"] == 0.75 and r["n_legal"] == 1
    assert r["share_slower"] == 0.0 and not r["recipe_matters"]  # illegal shapes don't count
    assert r["share_slower_fallback"] == 0.75  # the 11% fallbacks would be "slower"


def test_rq3_split_halves_choose_on_a_score_on_b():
    from fp4cost.analysis import rq3_detail, rq3_table
    # Half A picks mxfp4's "a"; the plain medians would pick "b", which is 2x slower under nvfp4.
    rows = []
    for m in (128, 256, 512):
        rows += [_row(m, "a", 12.0, recipe="mxfp4-rn", a=10.0, b=12.0),
                 _row(m, "b", 11.0, recipe="mxfp4-rn", a=11.0, b=11.0),
                 _row(m, "a", 10.0, recipe="nvfp4-rn", a=10.0, b=10.0),
                 _row(m, "b", 20.0, recipe="nvfp4-rn", a=20.0, b=20.0)]
    d = rq3_detail(pd.DataFrame(rows))
    fwd = d[d["src"] == "mxfp4-rn"]
    assert (fwd["src_config"] == "a").all() and fwd["noise_guarded"].all()
    assert (fwd["src_cfg_us_src"] == 12.0).all()  # scored on half B, not the 10.0 it was chosen on
    r = rq3_table(pd.DataFrame(rows)).set_index("src").loc["mxfp4-rn"]
    assert r["share_slower"] == 0.0 and not r["recipe_matters"] and bool(r["noise_guarded"])


def test_rq3_pair_with_no_legal_shapes():
    from fp4cost.analysis import rq3_table
    rows = []
    for m in (128, 256, 512):  # the recipes share no config at all
        rows += [_row(m, "a", 10.0, recipe="mxfp4-rn"), _row(m, "b", 10.0, recipe="nvfp4-rn")]
    t = rq3_table(pd.DataFrame(rows))
    assert len(t) == 2
    assert (t["n_legal"] == 0).all() and (t["share_illegal"] == 1.0).all()
    assert t["share_slower"].map(math.isnan).all() and not t["recipe_matters"].any()


def test_analyze_spread_script_end_to_end(tmp_path):
    import json
    import os
    import subprocess
    import sys
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    rows = []
    for m, src in [(128, "llama8b_qkv"), (256, "llama8b_qkv"), (512, "llama8b_mlp"), (4608, "wave_boundary")]:
        rows += [_row(m, "a", 10.0, source=src, recipe="mxfp4-rn", a=10.0, b=10.0),
                 _row(m, "b", 30.0, source=src, recipe="mxfp4-rn", a=30.0, b=30.0),
                 _row(m, "b", 10.0, source=src, recipe="nvfp4-rn", a=10.0, b=10.0),
                 _row(m, "c", 12.0, source=src, recipe="nvfp4-rn", a=12.0, b=12.0),
                 {**_row(m, "a", math.nan, source=src, recipe="nvfp4-rn"), "status": "compile_error"}]
    df = pd.DataFrame(rows)
    df["iqr_us"] = 0.1
    csv = tmp_path / "gemm_test.csv"
    df.to_csv(csv, index=False)

    out = subprocess.run([sys.executable, os.path.join(root, "scripts", "analyze_spread.py"), str(csv)],
                         cwd=tmp_path, capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    assert "== RQ3" in out.stdout and "share_illegal" in out.stdout and "Verdict" in out.stdout

    detail = pd.read_csv(tmp_path / "results" / "rq3_detail.csv")
    fwd = detail[detail["src"] == "mxfp4-rn"]
    assert len(fwd) == 4 and not fwd["legal_under_dst"].any() and (fwd["fallback_config"] == "b").all()
    summary = json.load(open(tmp_path / "results" / "spread_summary.json"))
    llama = [r for r in summary["rq3"] if r["src"] == "mxfp4-rn" and r["shape_set"] == "llama"][0]
    assert llama["n_illegal"] == 3 and llama["share_illegal"] == 1.0 and llama["recipe_matters"] is False


# ------------------------------------------------------------------ clock rule

def _clk(m, attempt=1, throttle=0, cmin=2400, cmed=2400, locked=0, t=10.0):
    r = _row(m, "a", t)
    r.update(backend="triton", gpu="g", attempt=attempt, block_throttle=throttle, block_clock_min=cmin,
             block_clock_med=cmed, clock_locked_mhz=locked)
    return r


def test_clock_rule_throttle_and_drop():
    from fp4cost.analysis import clock_filter
    rows = [_clk(128), _clk(256, throttle=0x20), _clk(512, cmin=2300), _clk(1024, cmin=2270),
            _clk(2048, throttle=0x1 | 0x2)]  # idle + app-clock bits are not "bad"
    f = clock_filter(pd.DataFrame(rows)).set_index("shape_M")
    assert f.loc[128, "clock_valid"] and f.loc[512, "clock_valid"] and f.loc[2048, "clock_valid"]
    assert not f.loc[256, "clock_valid"] and "sw_thermal" in f.loc[256, "clock_note"]
    assert not f.loc[1024, "clock_valid"]  # 2270 < 95% of the 2400 median


def test_clock_rule_uses_locked_clock_as_reference():
    from fp4cost.analysis import clock_filter
    rows = [_clk(m, cmin=2500, cmed=2500, locked=2700) for m in (128, 256, 512)]
    assert not clock_filter(pd.DataFrame(rows))["clock_valid"].any()  # 2500 < 95% of 2700
    rows = [_clk(m, cmin=2600, cmed=2600, locked=2700) for m in (128, 256, 512)]
    assert clock_filter(pd.DataFrame(rows))["clock_valid"].all()


def test_clock_rule_latest_attempt_wins_and_flags_repeat_failures():
    from fp4cost.analysis import apply_clock_rule, clock_filter, clock_table
    rows = [_clk(128), _clk(256, throttle=0x4, t=99.0), _clk(256, attempt=2, t=10.0),
            _clk(512, throttle=0x4), _clk(512, attempt=2, throttle=0x8)]
    df = pd.DataFrame(rows)
    f = clock_filter(df).set_index("shape_M")
    assert len(f) == 3 and f.loc[256, "attempt"] == 2 and f.loc[256, "median_us"] == 10.0
    assert f.loc[256, "clock_valid"] and not f.loc[512, "clock_valid"]
    assert sorted(apply_clock_rule(df)["shape_M"]) == [128, 256]
    assert len(apply_clock_rule(df, enabled=False)) == 3
    t = clock_table(df).iloc[0]
    assert (t["n_shapes"], t["n_invalid"], t["n_retimed"]) == (3, 1, 2)


def test_clock_rule_ignores_unknown_clocks_and_old_data():
    from fp4cost.analysis import clock_filter
    assert clock_filter(pd.DataFrame([_row(128, "a", 10.0)]))["clock_valid"].all()  # no clock columns
    rows = [_clk(128, throttle=-1, cmin=-1, cmed=-1)]  # NVML unavailable
    assert clock_filter(pd.DataFrame(rows))["clock_valid"].all()


def test_roofline_features():
    from fp4cost.models import roofline_features

    # ridge on the 5060 Ti: 380e12 / 448e9 ~ 848 flop/byte
    df = pd.DataFrame({"gpu": ["NVIDIA GeForce RTX 5060 Ti"] * 2, "bytes": [1e6, 1e6], "flops": [1e8, 1e10]})
    f = roofline_features(df)
    assert f["log2_ai_over_ridge"].iloc[0] < 0 < f["log2_ai_over_ridge"].iloc[1]   # memory- vs compute-bound
    assert np.isclose(2 ** f["log2_roofline_us"].iloc[0], 1e6 / 448e3)               # bandwidth term
    assert np.isclose(2 ** f["log2_roofline_us"].iloc[1], 1e10 / 380e6)              # compute term
    # quantizers: no flops, so no intensity column
    q = roofline_features(df.assign(flops=0))
    assert list(q.columns) == ["log2_roofline_us"]


def test_picked_regret_chooses_on_a_scores_on_b():
    from fp4cost.models import picked_regret

    t_a = np.array([1.0, 1.1, 1.2])   # config 0 got a lucky half A
    t_b = np.array([1.3, 1.1, 1.2])
    assert picked_regret(t_a, t_b, np.array([0])) == 0.0                     # the oracle's own pick
    assert np.isclose(picked_regret(t_a, t_b, np.array([1, 2])), 1.1 / 1.3 - 1)  # negative: kept, not clipped
    assert np.isclose(picked_regret(t_a, t_a, np.array([1, 2])), 0.1)          # unguarded would say 10%
    assert np.isnan(picked_regret(t_a, t_b, np.array([], dtype=int)))


def test_evaluate_guard_flag_and_equivalence():
    df = synthetic_gemm_sweep(n_configs=15, seed=2)
    guarded = evaluate(df, budgets=(1, 4), folds=3, splits=("shape",))
    assert guarded["noise_guarded"].all()
    # halves identical to the medians: guarded and unguarded give the same numbers
    same = evaluate(df.assign(median_a_us=df["median_us"], median_b_us=df["median_us"]), budgets=(1, 4), folds=3,
                    splits=("shape",))
    plain = evaluate(df.drop(columns=["median_a_us", "median_b_us"]), budgets=(1, 4), folds=3, splits=("shape",))
    assert not plain["noise_guarded"].any()
    cols = ["regret_mean", "regret_p90", "share_within"]
    assert np.allclose(same[cols], plain[cols], equal_nan=True)


def test_static_ranking_prefers_coverage_then_speed():
    from fp4cost.analysis import static_ranking

    ratio = pd.DataFrame({"fast_partial": [1.0, 1.0, np.nan], "mid": [1.1, 1.2, 1.3], "slow": [1.5, 1.6, 1.7]})
    assert static_ranking(ratio) == ["mid", "slow", "fast_partial"]
    # no config legal everywhere: most widely legal first, not the fastest on the shapes it ran
    ratio2 = pd.DataFrame({"a": [1.0, np.nan, np.nan], "b": [1.4, 1.3, np.nan], "c": [np.nan, 1.2, 1.1]})
    assert static_ranking(ratio2)[0] == "c"


def test_static_illegal_on_test_shape_is_counted():
    df = synthetic_gemm_sweep(n_configs=12, seed=3)
    x = df["config"].iloc[0]
    sid = df[["shape_M", "shape_N", "shape_K"]].astype(str).agg("x".join, axis=1)
    for c in ["median_us", "median_a_us", "median_b_us"]:
        fastest = df.groupby(sid)[c].transform("min")
        df.loc[df["config"] == x, c] = 0.5 * fastest[df["config"] == x]   # x is the best config on every shape...
    df = df[~((df["config"] == x) & (sid == sid.iloc[0]))]   # ...except one shape, where it is not ok
    ev = evaluate(df, budgets=(1,), folds=4, splits=("shape",)).set_index("method")
    # in the fold that holds out that shape, x is legal on all training shapes, so it is static
    assert ev.loc["static", "n_illegal"] == 1
    assert ev.loc["static_fb", "n_illegal"] == 0
    assert ev.loc["static", "share_illegal"] == 1 / ev.loc["static", "n_shapes"]
    for m in ["gbdt", "gbdt_phys", "gbdt_eff", "wave", "random"]:
        assert ev.loc[m, "n_illegal"] == 0
    # share_within counts the illegal shape as a miss; the regret columns skip it
    assert ev.loc["static", "share_within"] <= ev.loc["static_fb", "share_within"]


def test_cv_groups_projection_holds_out_all_m():
    from fp4cost.models import cv_groups
    from fp4cost.shapes import TOKEN_COUNTS

    df = synthetic_gemm_sweep(n_configs=5, seed=0)
    g = cv_groups(df, "projection")
    qkv = df["shape_source"] == "llama8b_qkv"
    assert g[qkv].nunique() == 1 and df.loc[qkv, "shape_M"].nunique() == len(TOKEN_COUNTS)  # every M of qkv together
    assert g[qkv].iloc[0] not in set(g[df["shape_source"] == "llama8b_down"])
    assert cv_groups(df, "shape").nunique() > g.nunique()
    with pytest.raises(ValueError):
        cv_groups(df, "random")


def _row_only(df):
    """One layout pipeline (D45): tests about other things use single-context data."""
    return df[df["cfg_LAYOUT"] == "row"].reset_index(drop=True)


def test_evaluate_projection_split():
    df = _row_only(synthetic_gemm_sweep(n_configs=20, seed=0))
    ev, shapes = evaluate(df, budgets=(1,), splits=("projection",), per_shape=True, score_set=None)
    assert (ev["split"] == "projection").all()
    # every shape is held out exactly once per method and budget
    n = df[["shape_M", "shape_N", "shape_K"]].drop_duplicates().shape[0]
    assert ev.set_index("method").loc["gbdt", "n_shapes"] == n
    assert shapes.groupby("method")["shape"].nunique().eq(n).all()
    assert {"group", "shape", "regret"} <= set(shapes.columns)


def test_evaluate_runs_both_splits_and_verdict_uses_primary(capsys):
    from fp4cost.analysis import RQ2_SPLIT, rq2_verdict

    df = synthetic_gemm_sweep(n_configs=10, seed=0)
    ev = evaluate(df, budgets=(1, 4), folds=3)
    printed = capsys.readouterr().out
    assert printed.index("decides the verdict") < printed.index("not part of the verdict")
    assert list(ev["role"].unique()) == ["primary", "robustness"]          # primary rows first
    assert set(ev.loc[ev["role"] == "primary", "split"]) == {RQ2_SPLIT}
    v = rq2_verdict(ev).set_index("method")
    prim = ev[(ev["split"] == RQ2_SPLIT) & (ev["k"] <= 4)].groupby("method")["share_within"].max()
    assert np.allclose(v["best_share_within"], prim.reindex(v.index))
    assert "best_share_within_projection" in v.columns
    with pytest.raises(ValueError):
        rq2_verdict(ev[ev["split"] != RQ2_SPLIT])


def test_robustness_split_skipped_with_one_group():
    df = synthetic_gemm_sweep(n_configs=8, seed=0)
    one = df[(df["shape_N"] == 4096) & (df["shape_K"] == 4096)]
    ev = evaluate(one, budgets=(1,), folds=2, verbose=False)
    assert set(ev["split"]) == {"shape"}


def test_rel_lstsq_fits_small_values_too():
    from fp4cost.models import rel_lstsq

    # a line cannot fit t = 5 + w^2 over 6..10005 us; plain least squares gives up on the small end
    w = np.arange(1, 101, dtype=float)
    y = 5 + w ** 2
    x = np.column_stack([np.ones_like(w), w])
    rel_err = lambda c: np.abs(x @ c - y) / y
    ols = np.linalg.lstsq(x, y, rcond=None)[0]
    rel = rel_lstsq(x, y)
    assert rel_err(rel)[:10].mean() < 0.2 * rel_err(ols)[:10].mean()
    assert np.mean(rel_err(rel) ** 2) <= np.mean(rel_err(ols) ** 2)   # it minimises relative error


def test_base_features_knob_types():
    from fp4cost.models import GBDT, base_features

    df = synthetic_gemm_sweep(n_configs=10, seed=0)
    rng = np.random.default_rng(0)
    df["cfg_persistent"] = rng.random(len(df)) < 0.5                       # boolean knob
    df["cfg_schedule"] = rng.choice(["coop", "pingpong", "basic"], len(df))  # non-ordinal knob
    df["cfg_split_k"] = rng.choice([0, 1, 3], len(df))                      # 0 and 1 must stay distinct
    f = base_features(df)
    assert set(f["cfg_persistent"].unique()) == {0, 1}
    assert isinstance(f["cfg_schedule"].dtype, pd.CategoricalDtype)
    assert f["cfg_split_k"].nunique() == 3
    assert (f["cfg_BLOCK_M"] == df["cfg_BLOCK_M"]).all()
    m = GBDT(False).fit(df)
    assert m.m.is_categorical_[list(f.columns).index("cfg_schedule")]
    assert np.isfinite(m.predict(df.iloc[:5].assign(cfg_schedule="unseen"))).all()   # unseen value: no crash


def test_gbdt_uses_a_categorical_knob():
    from fp4cost.models import GBDT

    # time depends only on a non-ordinal knob; a categorical split recovers it exactly
    df = synthetic_gemm_sweep(n_configs=6, seed=0)
    effect = {"b": 1.0, "a": 3.0, "c": 2.0}
    df["cfg_schedule"] = np.resize(list(effect), len(df))
    df["median_us"] = df["cfg_schedule"].map(effect) * 10
    pred = np.exp(GBDT(False).fit(df).predict(df))
    assert np.allclose(pred, df["median_us"], rtol=0.02)


def _dirty_sweep(seed=4):
    """Toy sweep with the mess real sweeps have: scattered failures (compile errors, wrong results),
    no config ok on every shape, one config ok on only 2 shapes, one shape where everything failed,
    and a fast config x that fails on exactly one shape."""
    rng = np.random.default_rng(seed)
    df = _row_only(synthetic_gemm_sweep(n_configs=24, seed=seed))
    sid = df[["shape_M", "shape_N", "shape_K"]].astype(str).agg("x".join, axis=1)
    shapes, cfgs = sid.unique(), df["config"].unique()
    x, rare = cfgs[0], cfgs[1]
    for c in ["median_us", "median_a_us", "median_b_us"]:                 # x: the static default when legal
        fastest = df.groupby(sid)[c].transform("min")
        df.loc[df["config"] == x, c] = 0.5 * fastest[df["config"] == x]
    bad = pd.Series(False, index=df.index)
    bad |= (df["config"] == x) & (sid == shapes[0])                        # x fails on one shape only
    for i, c in enumerate(cfgs[1:]):                                       # every other config fails somewhere
        bad |= (df["config"] == c) & (sid == shapes[1 + i % (len(shapes) - 2)])
    others = df["config"] != x
    bad |= others & (rng.random(len(df)) < 0.15)                           # scattered failures
    bad |= (df["config"] == rare) & ~sid.isin(shapes[2:4])                 # rare: ok on 2 shapes only
    bad &= ~((df["config"] == x) & (sid != shapes[0]))                     # keep x ok everywhere else
    dead = shapes[-1]
    bad |= sid == dead                                                     # everything failed here
    df.loc[bad, "status"] = rng.choice(["compile_error", "wrong"], int(bad.sum()))
    df.loc[bad, ["median_us", "median_a_us", "median_b_us"]] = np.nan
    return df, sid, x, dead


def test_dirty_sweep_has_no_universal_config():
    from fp4cost.models import static_order

    df, sid, x, dead = _dirty_sweep()
    ok = df[df["status"] == "ok"]
    n_ok_shapes = sid[ok.index].nunique()
    cover = ok.groupby("config").size()
    assert cover.max() < n_ok_shapes                                       # nothing is ok everywhere
    order = static_order(ok)
    assert cover[order[0]] == cover.max()                                  # most widely ok config first
    assert set(order) == set(ok["config"])


def test_evaluate_on_dirty_sweep():
    df, sid, x, dead = _dirty_sweep()
    ev, shapes = evaluate(df, budgets=(1, 4), folds=4, per_shape=True, verbose=False, score_set=None)
    ok = df[df["status"] == "ok"]
    n_ok_shapes = sid[ok.index].nunique()
    assert dead not in set(shapes["shape"])                                # all-failed shape: nothing to evaluate
    assert (ev["n_shapes"] == n_ok_shapes).all()                           # every other shape, once per split
    by = ev.set_index(["split", "method", "k"])
    for sp in ("shape", "projection"):
        # x is legal on every training shape in the fold that holds out its one failing shape,
        # so it is the static default there and has no pick on that shape
        assert by.loc[(sp, "static", 1), "n_illegal"] >= 1
        for m in ["static_fb", "random", "gbdt", "gbdt_phys", "gbdt_eff", "wave"]:
            assert by.loc[(sp, m, 1), "n_illegal"] == 0, m
    # every method except static always has a pick: finite regrets
    learned = shapes[shapes["method"] != "static"]
    assert learned["regret"].notna().all() and np.isfinite(learned["regret"]).all()
    # share_illegal and n_illegal agree; share_within counts the illegal shapes as misses
    st = ev[ev["method"] == "static"]
    assert np.allclose(st["share_illegal"], st["n_illegal"] / st["n_shapes"])
    assert (st["share_within"] <= 1 - st["share_illegal"] + 1e-12).all()


def test_evaluate_ignores_failed_rows():
    # a failed row with a (stale) tiny time must never be picked or become the oracle
    df, sid, x, dead = _dirty_sweep()
    trap = df[df["status"] != "ok"].index
    df.loc[trap, ["median_us", "median_a_us", "median_b_us"]] = 1e-3
    a = evaluate(df, budgets=(1, 4), folds=4, verbose=False)
    df.loc[trap, ["median_us", "median_a_us", "median_b_us"]] = np.nan
    b = evaluate(df, budgets=(1, 4), folds=4, verbose=False)
    cols = ["n_shapes", "n_illegal", "regret_mean", "share_within"]
    assert np.allclose(a[cols], b[cols], equal_nan=True)


def test_wave_model_pooled_fallback_for_rare_configs():
    from fp4cost.models import WaveModel

    df, sid, x, dead = _dirty_sweep()
    ok = df[df["status"] == "ok"]
    m = WaveModel().fit(ok)
    counts = ok.groupby("config").size()
    rare = counts[counts < 3].index
    assert len(rare) >= 1 and not (set(rare) & set(m.coef))               # fewer than 3 shapes: no own fit
    p = m.predict(ok[ok["config"].isin(rare)])
    assert np.isfinite(p).all()


def test_clock_rule_ignores_crash_rows():
    """A crash row (no clock data, D28) must not stand in for its shape's clock block, nor hide the
    shape's timed attempt."""
    from fp4cost.analysis import clock_filter
    base = {"backend": "triton", "family": "gemm", "recipe": "mxfp4-rn", "gpu": "g", "shape_M": 128,
            "shape_N": 1024, "shape_K": 4096, "sm_clock_max_mhz": 3000}
    crash = {**base, "config": "c", "status": "runtime_error", "detail": "CUDA context lost: x", "attempt": 1,
             "block_throttle": np.nan, "block_clock_min": np.nan, "block_clock_med": np.nan}
    hot = {**base, "status": "ok", "detail": "", "attempt": 1, "block_throttle": 0x40,
           "block_clock_min": 2300, "block_clock_med": 2400}
    other = {**base, "shape_M": 256, "config": "a", "status": "ok", "detail": "", "attempt": 1, "block_throttle": 0,
             "block_clock_min": 2700, "block_clock_med": 2700}
    df = pd.DataFrame([crash, {**hot, "config": "a"}, {**hot, "config": "b"}, other])
    f = clock_filter(df)
    assert not f.loc[f["shape_M"] == 128, "clock_valid"].any()          # throttled shape still rejected
    assert f.loc[f["shape_M"] == 256, "clock_valid"].all()
    # a crash during a re-time (attempt 2) does not make the attempt-1 timings disappear
    late = pd.DataFrame([{**crash, "attempt": 2}, {**hot, "config": "a"}, {**hot, "config": "b"}, other])
    assert set(clock_filter(late).loc[lambda d: d["shape_M"] == 128, "config"]) == {"a", "b"}


def _lost_retime_frame():
    base = {"backend": "triton", "family": "gemm", "recipe": "nvfp4-rn", "gpu": "g", "shape_N": 1024,
            "shape_K": 4096, "sm_clock_max_mhz": 3000, "status": "ok", "detail": "", "attempt": 1,
            "block_throttle": 0, "block_clock_min": 2700, "block_clock_med": 2750, "median_us": 10.0}
    rows = [{**base, "shape_M": 128, "config": c} for c in ("a", "b", "c")]
    rows[2].update(status="runtime_error", detail="CUDA context lost: timeout", block_throttle=np.nan,
                   block_clock_min=np.nan, block_clock_med=np.nan, median_us=np.nan)
    rows += [{**base, "shape_M": 256, "config": c} for c in ("a", "b", "c")]
    return base, pd.DataFrame(rows)


def test_lost_retime_replaces_only_the_lost_row():
    """D48: a one-config block at attempt 3 is a supplement. It replaces its config's lost row and
    must not make the shape's attempt-1 rows disappear (a re-time of a whole shape would)."""
    from fp4cost.analysis import LOST_RETIME_ATTEMPT, apply_clock_rule, clock_table
    base, df = _lost_retime_frame()
    supp = {**base, "shape_M": 128, "config": "c", "attempt": LOST_RETIME_ATTEMPT, "median_us": 11.0,
            "block_clock_min": 2690, "block_clock_med": 2740}
    f = apply_clock_rule(pd.concat([df, pd.DataFrame([supp])], ignore_index=True))
    s128 = f[f["shape_M"] == 128].set_index("config")
    assert sorted(s128.index) == ["a", "b", "c"]                      # one row per config, none lost
    assert s128.loc["c", "status"] == "ok" and s128.loc["c", "median_us"] == 11.0
    assert s128.loc["c", "attempt"] == LOST_RETIME_ATTEMPT and (s128.loc[["a", "b"], "attempt"] == 1).all()
    assert len(f) == 6
    t = clock_table(pd.concat([df, pd.DataFrame([supp])], ignore_index=True))
    assert (t["n_shapes"].iloc[0], t["n_invalid"].iloc[0], t["n_retimed"].iloc[0]) == (2, 0, 0)  # no shape re-time
    assert f["clock_valid"].dtype == bool


def test_lost_retime_never_replaces_a_timed_config_and_obeys_the_clock_rule():
    from fp4cost.analysis import LOST_RETIME_ATTEMPT, apply_clock_rule
    base, df = _lost_retime_frame()
    # a config the kept attempt timed: the supplement is ignored
    timed = {**base, "shape_M": 128, "config": "a", "attempt": LOST_RETIME_ATTEMPT, "median_us": 99.0}
    f = apply_clock_rule(pd.concat([df, pd.DataFrame([timed])], ignore_index=True)).set_index(["shape_M", "config"])
    assert f.loc[(128, "a"), "median_us"] == 10.0 and len(f) == 6
    # a throttled supplement block is ignored and the lost row stays
    hot = {**base, "shape_M": 128, "config": "c", "attempt": LOST_RETIME_ATTEMPT, "block_throttle": 0x40}
    f = apply_clock_rule(pd.concat([df, pd.DataFrame([hot])], ignore_index=True)).set_index(["shape_M", "config"])
    assert f.loc[(128, "c"), "status"] == "runtime_error" and len(f) == 6
    # so is one far below the run's clock reference (2750 MHz)
    slow = {**hot, "block_throttle": 0, "block_clock_min": 2400}
    f = apply_clock_rule(pd.concat([df, pd.DataFrame([slow])], ignore_index=True)).set_index(["shape_M", "config"])
    assert f.loc[(128, "c"), "status"] == "runtime_error"
    # a lost re-time that crashed again replaces the old crash row with the new one: still one row
    again = {**base, "shape_M": 128, "config": "c", "attempt": LOST_RETIME_ATTEMPT, "status": "runtime_error",
             "detail": "CUDA context lost: again", "block_throttle": np.nan, "block_clock_min": np.nan,
             "block_clock_med": np.nan}
    f = apply_clock_rule(pd.concat([df, pd.DataFrame([again])], ignore_index=True))
    assert len(f) == 6 and (f["config"] + f["shape_M"].astype(str)).is_unique


def test_scale_bytes_per_row_feature():
    from fp4cost.models import physics_features, scale_bytes_per_row
    df = pd.DataFrame({"recipe": ["mxfp4-rn-ocp", "nvfp4-rn", "mxfp4-rn-h32-ocp", "nvfp4-sr"],
                       "cfg_BLOCK_K": [32, 32, 1024, 256]})
    assert list(scale_bytes_per_row(df)) == [1, 2, 32, 16]          # BLOCK_K / group (32 for MX, 16 for NV)
    gem = synthetic_gemm_sweep(n_configs=4, seed=0)
    f = physics_features(gem)
    assert np.allclose(2 ** f["log2_scale_bytes_per_row"], gem["cfg_BLOCK_K"] / 32)


def test_evaluate_scores_pooled_recipes_per_recipe():
    # Two recipes share shape keys and config keys. Each (recipe, shape) is its own unit with its
    # own oracle and static default (D32); before, they were merged into one "shape" and the
    # oracle came from whichever recipe was faster. nvfp4 here is mxfp4 at 3x the time, so every
    # ratio-based result must be the same for the two recipes.
    from fp4cost.models import evaluate, static_order
    mx = _row_only(synthetic_gemm_sweep(seed=0)).assign(recipe="mxfp4-rn", backend="triton")
    nv = mx.assign(recipe="nvfp4-rn")
    for c in ["median_us", "median_a_us", "median_b_us"]:
        nv[c] = nv[c] * 3
    ev, rec = evaluate(pd.concat([mx, nv], ignore_index=True), budgets=(1, 4), splits=("shape",),
                       per_shape=True, verbose=False, score_set=None)
    alone = evaluate(mx, budgets=(1, 4), splits=("shape",), verbose=False, score_set=None)
    n_shapes = mx[["shape_M", "shape_N", "shape_K"]].drop_duplicates().shape[0]
    assert (ev["n_shapes"] == 2 * n_shapes).all()
    assert (alone["n_shapes"] == n_shapes).all()
    rec["recipe"] = rec["context"].str.split("/").str[1]
    rec["shape_only"] = rec["shape"].str.split("|").str[1]
    for m in ["static", "static_fb"]:
        r = rec[rec["method"] == m].pivot_table(index=["shape_only", "k"], columns="recipe", values="regret")
        assert np.allclose(r["mxfp4-rn"], r["nvfp4-rn"], equal_nan=True), m
        assert (r.min() > -0.5).all()           # a cross-recipe oracle would give about -2/3 or +2
    # the static methods do not depend on the other recipe's rows at all
    pooled = ev.set_index(["method", "k"]).loc[["static", "static_fb"], "regret_mean"]
    single = alone.set_index(["method", "k"]).loc[["static", "static_fb"], "regret_mean"]
    assert np.allclose(pooled.sort_index(), single.sort_index())
    with pytest.raises(ValueError, match="per context"):
        static_order(pd.concat([mx, nv]))


def test_layout_pipelines_are_separate_units():
    """D45: row and swz are separate contexts. Here the swz pipeline is the row one at 3x the time
    under other config keys: pooled, a cross-pipeline oracle would always be a row config; per
    pipeline, every ratio-based result is the same in both."""
    from fp4cost.models import evaluate
    row = _row_only(synthetic_gemm_sweep(seed=0)).assign(backend="triton")
    swz = row.assign(cfg_LAYOUT="swz", config=row["config"] + "_swz")
    for c in ["median_us", "median_a_us", "median_b_us"]:
        swz[c] = swz[c] * 3
    ev, rec = evaluate(pd.concat([row, swz], ignore_index=True), budgets=(1, 4), splits=("shape",),
                       per_shape=True, verbose=False, score_set=None)
    n_shapes = row[["shape_M", "shape_N", "shape_K"]].drop_duplicates().shape[0]
    assert (ev["n_shapes"] == 2 * n_shapes).all()
    rec["pipeline"] = rec["context"].str.split("/").str[2]
    assert set(rec["pipeline"]) == {"row", "swz"}
    rec["shape_only"] = rec["shape"].str.split("|").str[1]
    for m in ["static", "static_fb"]:
        r = rec[rec["method"] == m].pivot_table(index=["shape_only", "k"], columns="pipeline", values="regret")
        assert np.allclose(r["row"], r["swz"], equal_nan=True), m
        assert (r.min() > -0.5).all()           # a cross-pipeline oracle would give about -2/3 or +2


def test_gate_is_decided_by_the_swz_pipeline():
    from fp4cost.analysis import GATE_PIPELINE, spread_table
    df = synthetic_gemm_sweep(seed=0).assign(backend="triton")
    t = spread_table(df)
    llama = t[t["shape_set"] == "llama"]
    assert set(llama["pipeline"]) == {"row", "swz"}
    assert llama.set_index("pipeline")["gate_decides"].to_dict() == {"row": False, "swz": True}
    assert "reported only" in llama.set_index("pipeline").at["row", "note"]
    assert GATE_PIPELINE == "swz"
    # data with no swz rows at all (a pre-D41 run) is still decided by what it has
    old = _row_only(df).drop(columns=["cfg_LAYOUT"])
    assert spread_table(old).query("shape_set == 'llama'")["gate_decides"].all()


def test_layout_table_is_descriptive_per_shape():
    from fp4cost.analysis import layout_table
    df = synthetic_gemm_sweep(seed=0).assign(backend="triton")
    t = layout_table(df)
    n = df[["shape_M", "shape_N", "shape_K"]].drop_duplicates().shape[0]
    assert len(t) == n and (t["swz_over_row"] > 0).all()
    assert np.allclose(t["swz_over_row"], t["best_swz_us"] / t["best_row_us"])
    assert layout_table(_row_only(df)).empty            # one pipeline: nothing to compare
