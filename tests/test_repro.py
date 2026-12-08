"""Day-to-day reproducibility panel and comparison (D43), on the toy simulator. CPU only."""

import numpy as np
import pytest

from fp4cost.repro import REPRO_P90_MAX, build_panel, compare
from fp4cost.shapes import gemm_shapes
from fp4cost.synthetic import synthetic_gemm_sweep


@pytest.fixture(scope="module")
def sweep():
    return synthetic_gemm_sweep(n_configs=30, seed=0).assign(backend="triton")


def test_panel_rule(sweep):
    from fp4cost.analysis import LAYOUT_PIPELINE
    panel = build_panel(sweep, gemm_shapes(36))
    assert len(panel) == 6                                     # 3 quick shapes x 1 recipe x 2 pipelines (D45)
    lay = sweep.drop_duplicates("config").set_index("config")["cfg_LAYOUT"].map(LAYOUT_PIPELINE)
    for p in panel:
        assert p["configs"][0] == p["oracle"] and p["static"] in p["configs"]
        assert set(lay[p["configs"]]) == {p["pipeline"]}          # a panel never mixes pipelines
        assert 2 <= len(p["configs"]) <= 7 and len(set(p["configs"])) == len(p["configs"])
    ms = sorted(p["shape"]["M"] for p in panel)
    assert ms[0] == 1 and ms[-1] == 8192


def _rerun(df, scale, noise, seed):
    """Another night: every time scaled by `scale` (clocks, temperature) plus per-config noise."""
    rng = np.random.default_rng(seed)
    out = df.copy()
    f = scale * np.exp(rng.normal(0, noise, len(df)))
    for c in ("median_us", "median_a_us", "median_b_us"):
        out[c] = out[c] * f
    return out


def test_uniform_day_shift_moves_raw_times_not_ratios(sweep):
    panel = build_panel(sweep, gemm_shapes(36))
    r = compare({"sweep": sweep, "night1": _rerun(sweep, 1.04, 0.0, 1)}, panel)["summary"]
    assert r["raw_drift_median"] == pytest.approx(np.log(1.04))
    assert r["ratio_drift_median"] == pytest.approx(0.0, abs=1e-12)
    assert r["oracle_changed_share"] == 0.0


def test_large_config_dependent_drift_is_flagged(sweep):
    panel = build_panel(sweep, gemm_shapes(36))
    r = compare({"sweep": sweep, "n1": _rerun(sweep, 1.0, 0.10, 1), "n2": _rerun(sweep, 1.0, 0.10, 2)}, panel)
    s = r["summary"]
    assert s["n_pairs"] > 0 and s["ratio_drift_p90"] > REPRO_P90_MAX and s["verdict"] == "flag"
    assert set(r["stability"]["run"]) == {"sweep", "n1", "n2"}



def test_compare_keeps_pipelines_apart(sweep):
    """A config name present in both pipelines must only be read in its own panel block (D45)."""
    import pandas as pd
    from fp4cost.repro import _panel_rows
    p = next(b for b in build_panel(sweep, gemm_shapes(36)) if b["pipeline"] == "row")
    clash = sweep[sweep["config"].isin(p["configs"])].copy()
    clash["cfg_LAYOUT"] = "swz"                       # same names, other pipeline, 10x slower
    for c in ("median_us", "median_a_us", "median_b_us"):
        clash[c] = clash[c] * 10
    own = _panel_rows(sweep, [p], "run")
    mixed = _panel_rows(pd.concat([sweep, clash], ignore_index=True), [p], "run")
    assert len(own) > 0 and len(mixed) == len(own)
    assert np.allclose(sorted(mixed["t"]), sorted(own["t"]))


def test_timescale_breakdown_is_descriptive(sweep):
    """D51: per-decade drift table covers every non-oracle pair once and leaves the verdict alone."""
    from fp4cost.repro import REPRO_TIME_LABELS
    panel = build_panel(sweep, gemm_shapes(36))
    r = compare({"sweep": sweep, "n1": _rerun(sweep, 1.0, 0.10, 1)}, panel)
    ts, pairs = r["timescale"], r["pairs"]
    assert set(ts["time_bin"].astype(str)) <= set(REPRO_TIME_LABELS)
    assert ts["n"].sum() == (pairs["config"] != pairs["oracle"]).sum()
    assert r["summary"]["verdict"] == "flag" and "timescale" not in r["summary"]
