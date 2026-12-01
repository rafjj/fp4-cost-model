"""L2 flush modes (D33) and the cooldown guard (D34). CPU only: no GPU needed."""

import pytest
import torch

from fp4cost.harness import sweep as S
from fp4cost.harness.timing import L2Flusher


def test_flusher_rejects_unknown_mode():
    with pytest.raises(ValueError):
        L2Flusher(1 << 20, device="cpu", mode="zero")


def test_clean_flush_only_reads():
    f = L2Flusher(1 << 20, device="cpu")
    assert f.mode == "clean" and f.buf.numel() >= 64 << 20
    f.buf[:4] = 7  # a clean flush must not write the buffer
    f()
    assert f.buf[:4].tolist() == [7, 7, 7, 7]
    assert int(f._out) == f._words.sum().item()


def test_dirty_flush_writes():
    f = L2Flusher(1 << 20, device="cpu", mode="dirty")
    f.buf[:4] = 7
    f()
    assert int(f.buf.abs().sum()) == 0


def test_flush_buffer_is_at_least_twice_l2():
    assert L2Flusher(64 << 20, device="cpu").buf.numel() >= 128 << 20


class FakeTel:
    def __init__(self, temps):
        self.temps = list(temps)

    def sample(self):
        t = self.temps.pop(0) if len(self.temps) > 1 else self.temps[0]
        return {"temp_c": t, "sm_clock_mhz": 2500}


@pytest.fixture
def no_sleep(monkeypatch):
    monkeypatch.setattr(S.time, "sleep", lambda s: None)


def test_cooldown_noop_when_cool(no_sleep):
    thermal = {"base": 40}
    out = S._cool_down(FakeTel([44]), thermal, S.SweepOptions())
    assert out == {"base": 40, "target": 45, "temp0": 44, "s": 0.0, "reached": True}


def test_cooldown_waits_until_target(no_sleep):
    tel = FakeTel([72, 55, 50, 46, 45, 44])
    out = S._cool_down(tel, {"base": 40}, S.SweepOptions())
    assert out["reached"] and out["temp0"] == 72 and out["target"] == 45
    assert tel.temps == [44]  # stopped at the first reading <= target


def test_cooldown_floor(no_sleep):
    # optional floor (off by default, D34): with base 37 and floor 60 the target is 60 C
    out = S._cool_down(FakeTel([58]), {"base": 37}, S.SweepOptions(cooldown_floor_c=60))
    assert out["target"] == 60 and out["reached"] and out["s"] == 0.0


def test_cooldown_base_is_running_min(no_sleep):
    thermal = {"base": 45}
    S._cool_down(FakeTel([41]), thermal, S.SweepOptions())
    assert thermal["base"] == 41
    thermal = {"base": -1}  # NVML gave no reading at the start of the run
    S._cool_down(FakeTel([50]), thermal, S.SweepOptions())
    assert thermal["base"] == 50


def test_cooldown_gives_up_at_cap(monkeypatch):
    clock = [0.0]
    monkeypatch.setattr(S.time, "time", lambda: clock[0])
    monkeypatch.setattr(S.time, "sleep", lambda s: clock.__setitem__(0, clock[0] + s))
    out = S._cool_down(FakeTel([80]), {"base": 40}, S.SweepOptions(cooldown_max_s=5.0))
    assert not out["reached"] and out["s"] == pytest.approx(5.0)


def test_cooldown_off_or_no_nvml(no_sleep):
    out = S._cool_down(FakeTel([80]), {"base": 40}, S.SweepOptions(cooldown=False))
    assert out["s"] == 0.0 and not out["reached"]  # recorded, not waited for
    assert S._cool_down(FakeTel([-1]), {"base": -1}, S.SweepOptions()) == S._NO_COOL


def test_clock_edges():
    r = [{"sm_clock_mhz": c} for c in [2700] * 10 + [2600] * 80 + [2500] * 10]
    assert S._clock_edges(r) == {"first": 2700, "last": 2500}
    assert S._clock_edges([{"sm_clock_mhz": 2600}]) == {"first": 2600, "last": 2600}
    assert S._clock_edges([{"sm_clock_mhz": -1}]) == {"first": -1, "last": -1}


def test_new_columns_in_csv_fields():
    from fp4cost.backends import get_backend
    fields = S.csv_fields(get_backend("triton"), "gemm")
    for c in ("flush_mode", "temp_base", "cooldown_target_c", "temp_before_cooldown", "cooldown_s",
              "cooldown_reached", "temp_timing_start", "block_clock_first", "block_clock_last"):
        assert c in fields
