"""RQ4/RQ5 transfer with calibration shapes (D42), on the toy simulator. CPU only."""

import math

import numpy as np
import pandas as pd
import pytest

from fp4cost.analysis import (RQ5_RHO, TRANSFER_OUTCOMES, rq4_verdict, rq5_sensitivity, rq5_verdict,
                              transfer_verdict)
from fp4cost.models import calibration_to_within, common_features, evaluate_transfer, transfer_result
from fp4cost.synthetic import synthetic_gemm_sweep

INF = math.inf


@pytest.mark.parametrize("nt, ns, want", [
    (0, 1, "pass"), (0, INF, "pass"),            # zero-shot transfer
    (4, 8, "pass"), (5, 8, "fail"), (1, 1, "no_room"),
    (16, INF, "pass"), (17, INF, "inconclusive"),  # n_max = 32: 0.5 x 33 = 16.5
    (INF, 3, "fail"), (INF, INF, "not_reached"),
])
def test_transfer_verdict_over_n_cal(nt, ns, want):
    assert transfer_verdict(nt, ns, 32) == want and want in TRANSFER_OUTCOMES


def test_transfer_verdict_ranges():
    with pytest.raises(ValueError):
        transfer_verdict(1, 0, 32)          # scratch needs at least one calibration shape
    with pytest.raises(ValueError):
        transfer_verdict(33, 4, 32)
    with pytest.raises(ValueError):
        rq4_verdict(0, 4)                   # the k form starts at 1
    assert rq4_verdict(32, INF) == "pass" and rq4_verdict(33, INF) == "inconclusive"


def test_rq5_verdict_reports_both_parts():
    assert rq5_verdict("pass", True) == "pass+structure"
    assert rq5_verdict("not_reached", False) == "not_reached+no_structure"
    with pytest.raises(ValueError):
        rq5_verdict("maybe", True)


def test_common_features_drop_backend_specific_knobs():
    df = synthetic_gemm_sweep(n_configs=10, seed=0)
    f = common_features(df)
    assert {"log2_tile_m", "log2_tile_n", "log2_tile_k"} <= set(f.columns)
    assert not any(c.startswith("cfg_") for c in f.columns)
    # a backend that names its tile directly gives the same features
    other = df.drop(columns=[c for c in df.columns if c.startswith("cfg_")]).assign(
        tile_m=df["cfg_BLOCK_M"], tile_n=df["cfg_BLOCK_N"], tile_k=df["cfg_BLOCK_K"])
    pd.testing.assert_frame_equal(common_features(other)[sorted(f.columns)], f[sorted(f.columns)])
    assert "ctx_backend" in common_features(df.assign(backend="triton"), with_backend=True)


def _pair(n_configs=12):
    """Source and a target backend whose times differ per config, but with the same physics. The
    target reads swizzled scales only, as a CUTLASS GEMM does (D45: one layout pipeline)."""
    src = synthetic_gemm_sweep(n_configs=n_configs, seed=0).assign(backend="triton")
    tgt = src[src["cfg_LAYOUT"].isin(["swz", "swz_atom"])].copy().assign(backend="cutlass")
    rng = np.random.default_rng(1)
    f = dict(zip(tgt["config"].unique(), rng.uniform(0.8, 1.25, tgt["config"].nunique())))
    for c in ("median_us", "median_a_us", "median_b_us"):
        tgt[c] = tgt[c] * tgt["config"].map(f)
    return src, tgt


@pytest.fixture(scope="module")
def ev_pair():
    src, tgt = _pair()
    return src, tgt, *evaluate_transfer(src, tgt, n_cal=(0, 1, 2, 4), folds=3, seeds=2, calib_iter=20)


def test_calibration_shapes_never_include_test_shapes(ev_pair):
    src, tgt, ev, rec = ev_pair
    assert set(rec["n_cal"]) == {0, 1, 2, 4}
    assert set(rec.loc[rec["n_cal"] == 0, "arm"]) == {"transfer", "transfer_ridge", "baseline"}  # no scratch at 0
    assert set(rec.loc[rec["n_cal"] > 0, "arm"]) == {"transfer", "scratch", "transfer_ridge", "scratch_ridge",
                                                     "baseline"}
    assert (rec.loc[rec["n_cal"] == 0, "seed"] == 0).all()                            # one zero-shot draw
    # every held-out unit is scored once per (method, arm, n_cal, seed, k)
    dup = rec.groupby(["method", "arm", "n_cal", "seed", "k", "shape"]).size()
    assert (dup == 1).all()
    assert (ev["scored_on"] == "llama").all() and ev["n_cal_max"].iloc[0] > 0


def test_verdict_from_transfer_table(ev_pair):
    *_, ev, _ = ev_pair
    c = calibration_to_within(ev)
    assert set(c["arm"]) == {"transfer", "scratch", "transfer_ridge", "scratch_ridge"}
    r = transfer_result(ev, "gbdt_phys")
    assert r["verdict"] in TRANSFER_OUTCOMES and r["n_cal_max"] == ev["n_cal_max"].iloc[0]
    assert r["decides"] and r["residual"] == "gbdt"                     # D47: the GBDT pair decides
    rr = transfer_result(ev, "gbdt_phys", residual="ridge")
    assert not rr["decides"] and rr["verdict"] in TRANSFER_OUTCOMES     # the ridge pair is reported


def test_beating_baselines_is_required():
    ev = pd.DataFrame([
        # transfer reaches 0.85 at n_cal 0, but random already has 0.9: not a pass
        {"method": "gbdt_phys", "arm": "transfer", "n_cal": 0, "k": 4, "share_within": 0.85},
        {"method": "gbdt_phys", "arm": "scratch", "n_cal": 1, "k": 4, "share_within": 0.5},
        {"method": "random", "arm": "baseline", "n_cal": 0, "k": 4, "share_within": 0.9},
        {"method": "random", "arm": "baseline", "n_cal": 1, "k": 4, "share_within": 0.9},
    ]).assign(n_cal_max=8)
    r = transfer_result(ev, "gbdt_phys")
    assert not r["beats_baselines"] and r["verdict"] == "not_reached"


def test_rq5_sensitivity_within_phase():
    src, tgt = _pair(n_configs=20)
    out = rq5_sensitivity(src, tgt, n_boot=200)
    assert out["n_shapes"] > 4 and -1 <= out["rho_within_phase"] <= 1
    lo, hi = out["rho_within_phase_ci"]
    assert lo <= out["rho_within_phase"] <= hi or math.isclose(lo, hi)
    assert out["structure_pass"] == (lo >= RQ5_RHO)
    swz = src[src["cfg_LAYOUT"].isin(["swz", "swz_atom"])]
    same = rq5_sensitivity(src, swz.assign(backend="cutlass"), n_boot=200)   # source taken in swz too
    assert same["rho"] == pytest.approx(1.0) and same["structure_pass"]
    with pytest.raises(ValueError, match="pipeline"):
        rq5_sensitivity(src, src.assign(backend="cutlass"), n_boot=20)       # a target in two pipelines


def test_transfer_source_is_taken_in_the_target_pipeline(ev_pair):
    """D45: a row-major Triton config never trains the model that scores a swz-only target."""
    import fp4cost.models as M
    src, tgt, *_ = ev_pair
    seen = []
    orig = M.GBDT.fit
    def spy(self, df):
        seen.append(set(df["cfg_LAYOUT"]))
        return orig(self, df)
    M.GBDT.fit = spy
    try:
        evaluate_transfer(src, tgt, n_cal=(0,), folds=3, seeds=1, calib_iter=5)
    finally:
        M.GBDT.fit = orig
    assert seen and all(s <= {"swz", "swz_atom"} for s in seen)


def test_phase_gating_keeps_zero_shot_where_calibration_has_no_shape(ev_pair):
    """D47: on a test shape whose phase (decode / prefill) no calibration shape is in, both
    residual arms rank exactly as the zero-shot model does."""
    *_, rec = ev_pair
    zero = rec[(rec["n_cal"] == 0) & (rec["arm"] == "transfer")].set_index(["method", "k", "shape"])["regret"]
    tr = rec[(rec["n_cal"] > 0) & rec["arm"].isin(["transfer", "transfer_ridge"])]
    off = tr[tr["residual_applied"] == False]                                      # noqa: E712
    assert len(off) and len(tr[tr["residual_applied"] == True])                     # noqa: E712  both occur
    z = zero.reindex(pd.MultiIndex.from_frame(off[["method", "k", "shape"]])).to_numpy()
    assert np.allclose(off["regret"].to_numpy(), z, equal_nan=True)
    assert rec.loc[rec["arm"].isin(["scratch", "baseline"]), "residual_applied"].isna().all()


def test_share_residual_reported(ev_pair):
    *_, ev, _ = ev_pair
    t = ev[ev["arm"].str.startswith("transfer")]
    assert t["share_residual"].between(0, 1).all()
    assert (t.loc[t["n_cal"] == 0, "share_residual"] == 0).all()
    assert ev.loc[~ev["arm"].str.startswith("transfer"), "share_residual"].isna().all()


def test_ridge_residual_learns_a_config_effect_from_one_shape():
    """A linear config-level effect seen on one shape carries to another; a shape-level column
    that is constant on the calibration rows contributes nothing (D47)."""
    from fp4cost.models import RidgeResidual, ridge_design
    df = synthetic_gemm_sweep(n_configs=40, seed=0)
    key = df[["shape_M", "shape_N", "shape_K"]].astype(str).agg("x".join, axis=1)
    shapes = key.unique()
    cal, test = df[key == shapes[0]], df[key == shapes[1]]
    effect = lambda d: 0.3 * np.log2(d["cfg_BLOCK_M"].astype(float)) - 0.2 * np.log2(d["cfg_BLOCK_N"].astype(float))  # noqa: E731
    r = RidgeResidual().fit(cal, effect(cal).to_numpy())
    assert np.corrcoef(r.predict(test), effect(test))[0, 1] > 0.99
    x = ridge_design(cal)
    if "log2_ai_over_ridge" in x:
        j = r.cols.index("log2_ai_over_ridge")
        assert r.w[j] == 0.0
