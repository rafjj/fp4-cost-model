"""Gate over all Llama shapes per (backend, family, recipe); per-regime breakdown is descriptive (D35)."""

import pandas as pd
import pytest

from fp4cost.analysis import GATE_GROUP, regime_breakdown, spread_table

REGIMES = ["in_l2", "mixed", "dram"]


def _sweep(effect: dict, halves: bool, recipe="mxfp4-rn", other_slowdown=1.5):
    """12 quantizer shapes, 4 per regime, configs a and b. On shape i, b's time over a's is
    1 / effect[i] where effect lists the shapes on which b is faster, other_slowdown elsewhere."""
    rows = []
    for i in range(12):
        ta = 100.0
        tb = ta / effect[i] if i in effect else ta * other_slowdown
        for cfg, t in (("a", ta), ("b", tb)):
            r = {"backend": "triton", "family": "quant", "recipe": recipe, "regime": REGIMES[i // 4],
                 "shape_M": 128 * (i + 1), "shape_K": 4096, "shape_source": "llama8b_qkv_input",
                 "config": cfg, "status": "ok", "median_us": t}
            if halves:
                r["median_a_us"] = r["median_b_us"] = t
            rows.append(r)
    return pd.DataFrame(rows)


@pytest.mark.parametrize("halves", [False, True])
def test_one_gate_row_per_recipe(halves):
    df = pd.concat([_sweep({}, halves), _sweep({}, halves, recipe="nvfp4-rn")])
    t = spread_table(df)
    assert "regime" not in t.columns and len(t) == 2
    assert set(t["n_shapes"]) == {12}
    assert tuple(c for c in GATE_GROUP) == ("backend", "family", "recipe", "pipeline", "shape_set")


@pytest.mark.parametrize("halves", [False, True])
def test_moderate_effect_confined_to_one_regime_fails_aggregate(halves):
    # b is 1.3x faster on the 4 in_l2 shapes and 1.5x slower elsewhere: static default a.
    # The old per-regime gate would have passed (in_l2 median 1.3 >= 1.15); pooled it doesn't:
    # median 1.0, p90 1.3 < 1.5. The breakdown still shows it.
    df = _sweep({0: 1.3, 1: 1.3, 2: 1.3, 3: 1.3}, halves)
    g = spread_table(df).iloc[0]
    assert g["static_config"] == "a" and g["speedup_median"] == 1.0 and g["speedup_p90"] == pytest.approx(1.3)
    assert not g["gate_pass"]
    b = regime_breakdown(df).set_index("regime")
    assert "gate_pass" not in b.columns
    assert b.loc["in_l2", "speedup_median"] == pytest.approx(1.3)
    assert b.loc["in_l2", "own_static_config"] == "b" and b.loc["in_l2", "own_speedup_median"] == 1.0
    assert b.loc["dram", "speedup_median"] == 1.0
    assert set(b["n_shapes"]) == {4} and set(b["static_config"]) == {"a"}


@pytest.mark.parametrize("halves", [False, True])
def test_large_effect_on_three_of_twelve_shapes_passes(halves):
    # 1.6x on 3 of the 12 shapes (25%): the p90 arm catches it
    df = _sweep({4: 1.6, 5: 1.6, 6: 1.6}, halves)
    g = spread_table(df).iloc[0]
    assert g["static_config"] == "a" and g["speedup_median"] == 1.0
    assert g["speedup_p90"] >= 1.5 and g["gate_pass"]


def test_breakdown_is_reported_when_the_gate_passes_too():
    df = _sweep({4: 1.6, 5: 1.6, 6: 1.6}, halves=True)
    assert spread_table(df).iloc[0]["gate_pass"]
    b = regime_breakdown(df)
    assert list(b["regime"]) == sorted(REGIMES) and b["speedup_median"].notna().all()


def test_breakdown_notes_a_static_default_illegal_on_a_regime():
    # no config is legal everywhere: a fails on the dram shapes, b on the in_l2 shapes, so the
    # gate's static default is illegal on one regime and the breakdown says so instead of guessing
    df = _sweep({0: 1.3, 1: 1.3, 2: 1.3, 3: 1.3}, halves=True)
    df.loc[(df["regime"] == "dram") & (df["config"] == "a"), "status"] = "compile_error"
    df.loc[(df["regime"] == "in_l2") & (df["config"] == "b"), "status"] = "compile_error"
    static = spread_table(df).iloc[0]["static_config"]
    b = regime_breakdown(df).set_index("regime")
    dead = "dram" if static == "a" else "in_l2"
    assert pd.isna(b.loc[dead, "speedup_median"]) and "not legal" in b.loc[dead, "note"]
    assert b.drop(index=dead)["speedup_median"].notna().all()


def test_decode_shapes_are_in_the_llama_set():
    """D37: decode sizes M = 1, 16, 32, 64 join the Llama grid of both families and the gate."""
    from fp4cost.analysis import GATE_SET, shape_set
    from fp4cost.shapes import DECODE_TOKEN_COUNTS, LLAMA8B_LINEARS, gemm_shapes, quant_shapes

    assert DECODE_TOKEN_COUNTS == [1, 16, 32, 64]
    g = [s for s in gemm_shapes(36) if shape_set(s["source"]) == GATE_SET]
    assert len(g) == 40 and sum(s["M"] in DECODE_TOKEN_COUNTS for s in g) == 16
    for name, n, k in LLAMA8B_LINEARS:
        assert {s["M"] for s in g if s["N"] == n and s["K"] == k and s["source"] == f"llama8b_{name}"} >= {1, 16, 32, 64}
    q = quant_shapes(36)
    ql = [s for s in q if shape_set(s["source"]) == GATE_SET]
    assert len(ql) == 20 and sum(s["M"] in DECODE_TOKEN_COUNTS for s in ql) == 8
    # the old wave probes at M = 16, 32, 64 (K = 4096) are now Llama shapes, not duplicated as probes
    probes = {(s["M"], s["K"]) for s in q if s["source"] == "wave_probe"}
    assert not probes & {(16, 4096), (32, 4096), (64, 4096)} and (36, 4096) in probes


def test_quick_shapes_cover_decode_prefill_and_the_largest():
    from fp4cost.shapes import gemm_shapes, quant_shapes, quick_shapes

    g = quick_shapes(gemm_shapes(36))
    assert [(s["M"], s["N"], s["K"]) for s in g][0] == (1, 4096, 4096)       # o_proj decode
    assert (g[-1]["M"], g[-1]["N"], g[-1]["K"]) == (8192, 28672, 4096)       # gate_up, the longest block
    assert all(s["source"].startswith("llama") for s in g) and len(g) == 3
    q = quick_shapes(quant_shapes(36))
    assert (q[0]["M"], q[0]["K"]) == (1, 4096) and (q[-1]["M"], q[-1]["K"]) == (8192, 14336)
