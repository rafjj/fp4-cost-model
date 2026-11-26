"""features.py: occupancy limits, wave features, roofline and L2 regime, on hand-computed cases.

Register rules and the driver comparison are in test_occupancy.py.
"""

import math

import pandas as pd
import pytest

from fp4cost import features
from fp4cost.models import roofline_features

DEV = {"capability": "sm_120", "max_threads_per_sm": 1536, "regs_per_sm": 65536, "smem_per_sm": 102400}


# ---------------------------------------------------------------- ctas_per_sm: which limit binds

@pytest.mark.parametrize("warps,regs,smem,want,binding", [
    (1, 16, 0, 24, "CTA cap"),             # threads allow 48, registers 64: the cap of 24 wins
    (4, 32, 0, 12, "threads"),             # 1536 / 128 = 12; registers would allow 16
    (8, 64, 0, 4, "registers"),            # 2048/warp: 8 per sub-partition, 32 warps -> 4; threads allow 6
    (4, 32, 40 * 1024, 2, "shared memory"),  # (40 KB + 1 KB) -> 102400 // 41984 = 2
    (4, 0, 0, 12, "unknown regs ignored"),   # n_regs <= 0 (unknown): no register limit
    (4, 32, 100 * 1024, 0, "smem too big"),  # 100 KB + 1 KB > 100 KB per SM: cannot launch
])
def test_ctas_per_sm_binding_limit(warps, regs, smem, want, binding):
    assert features.ctas_per_sm(warps, regs, smem, DEV) == want, binding


def test_ctas_per_sm_unknown_capability_uses_cap_16():
    assert features.ctas_per_sm(1, 16, 0, {**DEV, "capability": "sm_999"}) == 16


def test_ctas_per_sm_ignores_smem_when_device_size_unknown():
    assert features.ctas_per_sm(4, 32, 40 * 1024, {**DEV, "smem_per_sm": 0}) == 12


# ---------------------------------------------------------------- wave_features

def test_wave_features_exact_multiple():
    f = features.wave_features(grid=72, occ=2, sm_count=36)      # 72 slots, 72 CTAs: one full wave
    assert (f["slots"], f["waves"], f["tail_ctas"]) == (72, 1, 72)
    assert f["tail_util"] == 1.0 and f["wave_eff"] == 1.0


def test_wave_features_one_cta_over():
    f = features.wave_features(grid=73, occ=2, sm_count=36)      # second wave holds a single CTA
    assert (f["waves"], f["tail_ctas"]) == (2, 1)
    assert f["tail_util"] == pytest.approx(1 / 72)
    assert f["wave_eff"] == pytest.approx(73 / 144)


def test_wave_features_partial_first_wave():
    f = features.wave_features(grid=10, occ=4, sm_count=36)
    assert (f["slots"], f["waves"], f["tail_ctas"]) == (144, 1, 10)
    assert f["tail_util"] == pytest.approx(10 / 144) == f["wave_eff"]


def test_wave_features_empty_grid():
    f = features.wave_features(grid=0, occ=2, sm_count=36)
    assert (f["waves"], f["tail_ctas"], f["tail_util"], f["wave_eff"]) == (0, 0, 0.0, 0.0)


def test_wave_features_zero_occupancy_counts_one_slot():
    # occ = 0 means the occupancy estimate says the kernel cannot launch; for a kernel that did
    # run, that is an estimate bug. The function then assumes one slot rather than dividing by 0.
    assert features.wave_features(grid=5, occ=0, sm_count=36)["waves"] == 5


# ---------------------------------------------------------------- roofline_us

def test_roofline_memory_bound():
    # 448 MB at 448 GB/s = 1 ms
    assert features.roofline_us(448_000_000, 0, 448.0, 380.0) == pytest.approx(1000.0)


def test_roofline_compute_bound():
    # 380 GFLOP at 380 TFLOP/s = 1 ms, more than the 1 us memory time
    assert features.roofline_us(448_000, 380e9, 448.0, 380.0) == pytest.approx(1000.0)


def test_roofline_matches_model_features():
    # models.roofline_features is the vectorised version used by the GBDTs: same numbers
    df = pd.DataFrame({"gpu": ["NVIDIA GeForce RTX 5060 Ti"] * 3,
                       "bytes": [1e6, 1e8, 3e7], "flops": [0, 1e12, 5e10]})
    got = 2 ** roofline_features(df)["log2_roofline_us"]
    peaks = features.device_peaks("NVIDIA GeForce RTX 5060 Ti")
    want = [features.roofline_us(b, f, peaks["dram_gbps"], peaks["fp4_tflops"]) for b, f in zip(df.bytes, df.flops)]
    assert got.to_numpy() == pytest.approx(want)


# ---------------------------------------------------------------- l2_regime

L2 = 32 << 20


@pytest.mark.parametrize("ws,want", [
    (0, "in_l2"),
    (L2 // 2, "in_l2"),          # boundary: half of L2 still counts as in L2
    (L2 // 2 + 1, "mixed"),
    (2 * L2 - 1, "mixed"),
    (2 * L2, "dram"),            # boundary: twice L2 counts as DRAM
    (100 * L2, "dram"),
])
def test_l2_regime_boundaries(ws, want):
    assert features.l2_regime(ws, L2) == want


def test_device_peaks_unknown_gpu_falls_back():
    assert features.device_peaks("some other gpu") == features.DEFAULT_PEAKS
    assert math.isclose(features.device_peaks("NVIDIA GeForce RTX 5060 Ti")["dram_gbps"], 448.0)
