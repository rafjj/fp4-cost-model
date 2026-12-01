"""D40: one "within 5%" criterion for RQ2 and RQ4, Llama-set scoring, every k from 1 to 64."""

import math

import numpy as np
import pandas as pd
import pytest

from fp4cost.analysis import RQ4_K_MAX, RQ4_OUTCOMES, RQ4_SHARE, RQ2_SHARE, rq2_verdict, rq4_verdict
from fp4cost.models import RQ4_BUDGETS, evaluate, measurements_to_within
from fp4cost.synthetic import synthetic_gemm_sweep

INF = math.inf


@pytest.mark.parametrize("kt, ks, want", [
    (4, 8, "pass"), (5, 8, "fail"), (8, 16, "pass"),          # both reached: ratio <= 0.5
    (1, 1, "no_room"), (2, 1, "fail"),                         # scratch at k=1: nothing to save
    (32, INF, "pass"), (33, INF, "inconclusive"), (64, INF, "inconclusive"),  # transfer only
    (INF, 8, "fail"), (INF, 1, "fail"),                        # scratch only
    (INF, INF, "not_reached"),                                 # neither: never a pass
])
def test_rq4_verdict_cases(kt, ks, want):
    assert rq4_verdict(kt, ks) == want and want in RQ4_OUTCOMES


@pytest.mark.parametrize("bad", [0, 65, 2.5, -1])
def test_rq4_verdict_rejects_off_grid_k(bad):
    with pytest.raises(ValueError):
        rq4_verdict(bad, 8)
    with pytest.raises(ValueError):
        rq4_verdict(8, bad)


def test_rq4_share_is_rq2_share():
    assert RQ4_SHARE == RQ2_SHARE and RQ4_K_MAX == 64 and RQ4_BUDGETS == tuple(range(1, 65))


def _ev(shares, medians=None, method="m"):
    """evaluate()-shaped table over every k in 1..64."""
    medians = medians if medians is not None else [0.1] * 64
    return pd.DataFrame({"method": method, "k": list(RQ4_BUDGETS), "within": 0.05, "split": "shape",
                         "share_within": shares, "regret_median": medians,
                         "regret_p90": [0.2] * 64})


def test_measurements_to_within_uses_the_share_not_the_median():
    # median regret <= 5% from k=3 (old definition), but 80% of shapes only from k=10
    shares = [0.5] * 9 + [0.8] * 55
    medians = [0.1, 0.1] + [0.04] * 62
    r = measurements_to_within(_ev(shares, medians)).set_index("method")
    assert r.loc["m", "k"] == 10 and r.loc["m", "k_median"] == 3


def test_measurements_to_within_never_reached_is_inf():
    r = measurements_to_within(_ev([0.79] * 64)).set_index("method")
    assert math.isinf(r.loc["m", "k"]) and pd.isna(r.loc["m", "regret_median_at_k"])


def test_measurements_to_within_needs_every_k():
    ev = _ev([0.9] * 64)
    with pytest.raises(ValueError, match="RQ4_BUDGETS"):
        measurements_to_within(ev[ev["k"].isin([1, 2, 4, 8, 16, 32, 64])])
    with pytest.raises(ValueError):
        measurements_to_within(ev.assign(within=0.10))


def test_measurements_to_within_reads_the_primary_split_only():
    ev = pd.concat([_ev([0.9] * 64), _ev([0.0] * 64).assign(split="projection")])
    assert measurements_to_within(ev).set_index("method").loc["m", "k"] == 1


@pytest.fixture(scope="module")
def sweep_df():
    return synthetic_gemm_sweep(seed=0)


@pytest.fixture(scope="module")
def ev64(sweep_df):
    return evaluate(sweep_df, budgets=RQ4_BUDGETS, folds=3, splits=("shape",), verbose=False, per_shape=True)


def test_shares_never_fall_with_k_without_the_noise_guard(sweep_df):
    """Nested picks (models: top-k of one ranking; random: first k of one permutation) make the
    share monotone in k when a pick is chosen and scored on the same timings. With split-half
    medians (chosen on half a, scored on half b) a larger k can swap the pick for one that is
    faster on a but slower on b, so small dips remain there (D40)."""
    plain = sweep_df.drop(columns=["median_a_us", "median_b_us"])
    ev = evaluate(plain, budgets=RQ4_BUDGETS, folds=3, splits=("shape",), verbose=False)
    for m, g in ev.groupby("method"):
        s = g.sort_values("k")["share_within"].to_numpy()
        assert (np.diff(s) >= -1e-12).all(), m
        # so RQ2's best share over k <= 4 is the share at k = 4: the full grid doesn't change it
        assert g.loc[g["k"] <= 4, "share_within"].max() == g.loc[g["k"] == 4, "share_within"].iloc[0], m


def test_scored_on_llama_with_stress_on_the_side(sweep_df, ev64):
    ev, recs = ev64
    assert (ev["scored_on"] == "llama").all()
    llama = recs[recs["scored"]]
    assert set(llama["shape_set"]) == {"llama"} and (recs.loc[~recs["scored"], "shape_set"] == "stress").all()
    row = ev[(ev["method"] == "random") & (ev["k"] == 1)].iloc[0]
    assert row["n_shapes"] == llama[(llama["method"] == "random") & (llama["k"] == 1)].shape[0]
    assert row["n_shapes_other"] > 0 and not pd.isna(row["share_within_other"])
    # scoring every shape gives more units than the Llama set alone
    every = evaluate(sweep_df, budgets=(1,), folds=3, splits=("shape",), verbose=False, score_set=None)
    assert (every["scored_on"] == "all").all()
    assert every.set_index("method").loc["random", "n_shapes"] == row["n_shapes"] + row["n_shapes_other"]


def test_rq2_verdict_reports_the_stress_share(ev64):
    ev, _ = ev64
    v = rq2_verdict(ev)
    assert (v["scored_on"] == "llama").all() and "best_share_within_other" in v.columns
