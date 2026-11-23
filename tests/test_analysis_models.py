"""Analysis + model pipeline on the toy simulator (CPU only, no Triton launches)."""

import pandas as pd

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
    ev = evaluate(df, budgets=(4,), folds=3).set_index("method")
    assert ev.loc["gbdt_phys", "regret_mean"] < ev.loc["random", "regret_mean"]
    assert ev.loc["wave", "regret_mean"] < ev.loc["random", "regret_mean"]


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
    ev = pd.DataFrame({"method": ["m", "m", "r"], "k": [2, 8, 4], "within_5pct": [0.85, 0.99, 0.5]})
    v = rq2_verdict(ev).set_index("method")
    assert v.loc["m", "success"] and not v.loc["r", "success"]  # k=8 doesn't count, k=2 does
    assert rq4_verdict(4, 8) and not rq4_verdict(5, 8)
