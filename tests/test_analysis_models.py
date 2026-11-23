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
