"""Backend interface, the sweep's backend column, and keeping backends apart in the analysis."""

import os

import pandas as pd
import pytest
import torch

from fp4cost.backends import BACKENDS, get_backend
from fp4cost.harness.sweep import csv_fields
from fp4cost.reference import Recipe

MX = Recipe("mxfp4", "rn", 0, "ocp")
NV = Recipe("nvfp4", "rn", 0, "ocp")

# Every registered backend runs the interface and sweep tests below. A new backend (CUTLASS,
# hand-written CUDA) is picked up by registering it in fp4cost.backends.BACKENDS; families it does
# not implement are skipped.
BACKEND_NAMES = sorted(BACKENDS)
SHAPES = {"quant": {"M": 128, "K": 256, "source": "llama8b_test"},
          "had_quant": {"M": 128, "K": 256, "source": "llama8b_test"},
          "gemm": {"M": 128, "N": 128, "K": 256, "source": "llama8b_test"}}
# kernels each backend launches per timed call; a new backend must declare its own
KERNELS_PER_CALL = {"triton": {"quant": 1, "gemm": 1}}


@pytest.fixture(params=BACKEND_NAMES)
def backend(request):
    return get_backend(request.param)


def _family(b, prefer=("quant", "gemm")):
    """The first of `prefer` this backend implements: the family its sweep tests run on."""
    return next(f for f in prefer if f in b.families)


def _need(b, family):
    if family not in b.families:
        pytest.skip(f"{b.name} has no {family} kernels")


def _small_configs(b, family, recipe, n):
    """n cheap configs: small tiles where the backend has a BLOCK_M knob, else the first n."""
    space = b.config_space(family, recipe)
    small = [c for c in space if getattr(c, "BLOCK_M", 0) <= 64]
    return (small or space)[:n]


def _patched(b, before=None, after=None):
    """The same backend with hooks around every launch: before(cfg) may raise; after(cfg, inputs,
    result) may change the result. Subclasses the backend's own class, so it works for any backend."""
    cls = type(b)

    class Patched(cls):
        def quantize(self, x, recipe, cfg, **kw):
            if before:
                before(cfg)
            r = super().quantize(x, recipe, cfg, **kw)
            return after(cfg, (x,), r) if after else r

        def gemm(self, a, bb, cfg, **kw):
            if before:
                before(cfg)
            r = super().gemm(a, bb, cfg, **kw)
            return after(cfg, (a, bb), r) if after else r

    Patched.__name__ = f"Patched{cls.__name__}"
    return Patched()


def _leaves_unwritten(b, bad_cfg, region):
    """The same backend, except that launches of bad_cfg leave `region` of the first output buffer
    (GEMM: out, quantizer: the packed codes) as it was before the launch: a kernel that never
    writes part of its output."""
    cls = type(b)

    class Unwritten(cls):
        def _keep(self, buf, cfg, launch):
            saved = buf[region].clone()
            r = launch()
            if cfg == bad_cfg:
                buf[region] = saved
            return r

        def quantize(self, x, recipe, cfg, *, out, **kw):
            return self._keep(out[0], cfg, lambda: super(Unwritten, self).quantize(x, recipe, cfg, out=out, **kw))

        def gemm(self, a, bb, cfg, *, out, **kw):
            return self._keep(out, cfg, lambda: super(Unwritten, self).gemm(a, bb, cfg, out=out, **kw))

    Unwritten.__name__ = f"Unwritten{cls.__name__}"
    return Unwritten()


def test_registry():
    assert "triton" in BACKENDS
    for name in BACKEND_NAMES:
        assert get_backend(name).name == name
    with pytest.raises(ValueError):
        get_backend("nope")


@pytest.mark.parametrize("family", ["quant", "had_quant", "gemm"])
def test_csv_fields(backend, family):
    _need(backend, family)
    b = backend
    f = csv_fields(b, family)
    assert f[0] == "backend" and len(f) == len(set(f))
    assert all(f"cfg_{k}" in f for k in b.config_fields(family))
    assert "threads_per_cta" in f


@pytest.mark.parametrize("family,recipe", [("quant", MX), ("quant", NV), ("gemm", MX), ("gemm", NV)])
def test_config_space(backend, family, recipe):
    _need(backend, family)
    b = backend
    cfgs = b.config_space(family, recipe)
    keys = [c.key() for c in cfgs]
    assert cfgs and len(keys) == len(set(keys))
    assert set(cfgs[0].as_dict()) == set(b.config_fields(family))


# ------------------------------------------------------------------ sweep on the GPU

gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")


@gpu
@pytest.mark.parametrize("family", ["quant", "gemm"])
def test_sweep_writes_backend_column_and_resumes(tmp_path, backend, family):
    from fp4cost.harness.device import device_info
    from fp4cost.harness.sweep import SweepOptions, sweep
    _need(backend, family)
    b, dev, shape = backend, device_info(), SHAPES[family]
    small = _small_configs(b, family, MX, 2)
    out = str(tmp_path / "t.csv")
    opts = SweepOptions(reps=4, warmup=1)
    sweep(family, MX, [shape], small, dev, out, opts, backend=b)
    df = pd.read_csv(out)
    assert list(df.columns) == csv_fields(b, family)
    assert len(df) == 2 and (df["backend"] == b.name).all() and (df["status"] == "ok").all()
    assert ((df["threads_per_cta"] > 0) & (df["threads_per_cta"] % 32 == 0)).all()
    if "cfg_num_warps" in df:
        assert (df["threads_per_cta"] == 32 * df["cfg_num_warps"]).all()
    assert df[["median_a_us", "median_b_us"]].notna().all().all()

    sweep(family, MX, [shape], small, dev, out, opts, backend=b)  # resume: nothing left to do
    assert len(pd.read_csv(out)) == 2


@gpu
def test_sweep_refuses_csv_from_another_column_set(tmp_path, backend):
    from fp4cost.harness.device import device_info
    from fp4cost.harness.sweep import SweepOptions, sweep
    b, fam = backend, _family(backend)
    out = tmp_path / "t.csv"
    out.write_text("family,recipe,config\n")  # pre-backend layout
    with pytest.raises(SystemExit):
        sweep(fam, MX, [SHAPES[fam]], b.config_space(fam, MX)[:1],
              device_info(), str(out), SweepOptions(reps=2, warmup=1), backend=b)


# ------------------------------------------------------------------ analysis keeps backends apart

def _row(backend, m, cfg, t, recipe="mxfp4-rn"):
    return {"backend": backend, "family": "gemm", "recipe": recipe, "regime": "dram", "shape_M": m,
            "shape_N": 1024, "shape_K": 4096, "shape_source": "llama8b_qkv", "config": cfg, "status": "ok",
            "median_us": t, "median_a_us": t, "median_b_us": t, "iqr_us": 0.1}


def _two_backends():
    # Same config names in both backends. Triton: "a" always best, no spread.
    # CUDA: the best config alternates, so its static default is 2x off on half the shapes.
    rows = []
    for i, m in enumerate((128, 256, 512, 1024)):
        rows += [_row("triton", m, "a", 10.0), _row("triton", m, "b", 11.0)]
        ta, tb = (10.0, 30.0) if i % 2 else (30.0, 10.0)
        rows += [_row("cuda", m, "a", ta), _row("cuda", m, "b", tb)]
    df = pd.DataFrame(rows)
    # D45: a backend other than Triton must say which scale layout it reads
    df["cfg_LAYOUT"] = df["backend"].map({"triton": "row", "cuda": "swz"})
    return df


def test_backend_without_a_layout_is_refused():
    """D45: rows with no cfg_LAYOUT from a backend with no default pipeline are never pooled."""
    from fp4cost.analysis import spread_table
    with pytest.raises(ValueError, match="cfg_LAYOUT"):
        spread_table(_two_backends().drop(columns="cfg_LAYOUT"))


def test_spread_is_per_backend():
    from fp4cost.analysis import legality_table, noise_table, spread_table
    t = spread_table(_two_backends()).set_index("backend")
    assert t.loc["triton", "speedup_max"] == 1.0 and not t.loc["triton", "gate_pass"]
    assert t.loc["cuda", "speedup_max"] == 3.0 and t.loc["cuda", "gate_pass"]
    assert set(legality_table(_two_backends())["backend"]) == {"triton", "cuda"}
    assert set(noise_table(_two_backends())["backend"]) == {"triton", "cuda"}


def test_rq3_never_matches_configs_across_backends():
    from fp4cost.analysis import rq3_table
    df = _two_backends()
    nv = df.assign(recipe="nvfp4-rn")
    nv.loc[nv["backend"] == "cuda", "config"] = nv.loc[nv["backend"] == "cuda", "config"].map({"a": "b", "b": "a"})
    t = rq3_table(pd.concat([df, nv]))
    assert set(t["backend"]) == {"triton", "cuda"} and (t["n_shapes"] == 4).all()
    assert not t[t["backend"] == "triton"]["recipe_matters"].any()  # triton's best is the same for both
    assert t[t["backend"] == "cuda"]["recipe_matters"].all()        # cuda's flips with the recipe


def test_missing_backend_column_means_triton():
    from fp4cost.analysis import spread_table
    t = spread_table(_two_backends().query("backend == 'triton'").drop(columns="backend"))
    assert list(t["backend"]) == ["triton"]


def test_evaluate_refuses_mixed_backends():
    from fp4cost.models import evaluate
    from fp4cost.synthetic import synthetic_gemm_sweep
    df = synthetic_gemm_sweep()
    mixed = pd.concat([df.assign(backend="triton"), df.assign(backend="cuda")])
    with pytest.raises(ValueError):
        evaluate(mixed)
    assert len(evaluate(df.assign(backend="triton"), budgets=(1,))) > 0


def test_run_spread_has_backend_flag():
    import subprocess
    import sys
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    out = subprocess.run([sys.executable, os.path.join(root, "scripts", "run_spread.py"), "--help"],
                         capture_output=True, text=True)
    assert out.returncode == 0 and "--backend" in out.stdout


class _FakeTelemetry:
    """Reports thermal throttling for the first `bad` readings, then a clean clock."""

    def __init__(self, bad):
        self.n, self.bad = 0, bad

    def sample(self):
        self.n += 1
        throttled = self.n <= self.bad
        return {"sm_clock_mhz": 2300 if throttled else 2700, "mem_clock_mhz": 14000, "temp_c": 60,
                "power_w": 100.0, "throttle": 0x40 if throttled else 0}


@gpu
def test_sweep_retimes_throttled_shape_once(tmp_path, backend):
    from fp4cost.harness.device import device_info
    from fp4cost.harness.sweep import SweepOptions, sweep
    from fp4cost.analysis import apply_clock_rule
    b, dev, fam = backend, device_info(), _family(backend)
    cfgs = _small_configs(b, fam, MX, 2)
    out = str(tmp_path / "t.csv")
    shapes = [SHAPES[fam]]
    # first attempt: every reading throttled; the re-time is clean
    # readings in the first attempt: 1 warm-up (min 0 s) + 1 before timing + 2 configs x 4 reps
    sweep(fam, MX, shapes, cfgs, dev, out, SweepOptions(reps=4, warmup=1, warmup_min_s=0), backend=b,
          telemetry=_FakeTelemetry(bad=1 + 1 + 2 * 4))
    df = pd.read_csv(out)
    assert sorted(df["attempt"].unique()) == [1, 2]
    first, second = df[df["attempt"] == 1], df[df["attempt"] == 2]
    assert (first["block_throttle"] == 0x40).all() and (second["block_throttle"] == 0).all()
    assert (second["block_clock_min"] == 2700).all()
    assert len(apply_clock_rule(df)) == 2 and (apply_clock_rule(df)["attempt"] == 2).all()

    # a second sweep call doesn't re-time again
    sweep(fam, MX, shapes, cfgs, dev, out, SweepOptions(reps=4, warmup=1), backend=b,
          telemetry=_FakeTelemetry(bad=0))
    assert len(pd.read_csv(out)) == 4


@gpu
def test_sweep_flags_shape_still_throttled_after_retime(tmp_path, backend):
    from fp4cost.harness.device import device_info
    from fp4cost.harness.sweep import SweepOptions, sweep
    from fp4cost.analysis import apply_clock_rule, clock_filter
    b, dev, fam = backend, device_info(), _family(backend)
    cfgs = _small_configs(b, fam, MX, 2)
    out = str(tmp_path / "t.csv")
    sweep(fam, MX, [SHAPES[fam]], cfgs, dev, out,
          SweepOptions(reps=4, warmup=1), backend=b, telemetry=_FakeTelemetry(bad=10**6))
    df = pd.read_csv(out)
    assert df["attempt"].max() == 2  # re-timed exactly once
    assert not clock_filter(df)["clock_valid"].any() and apply_clock_rule(df).empty


@gpu
def test_sweep_checks_every_seed_and_saves_failing_input(tmp_path, backend):
    """A config that is wrong on input 3 only must be caught, marked wrong, and its input saved."""
    from fp4cost.harness.device import device_info
    from fp4cost.harness.sweep import SweepOptions, sweep
    from fp4cost.inputs import input_kind, input_seed, make_input
    from fp4cost.reference import quantize
    fam = _family(backend)
    shape = SHAPES[fam]
    if fam == "quant":
        first3 = make_input(128, 256, input_seed(shape, MX.tag(), 3), input_kind(3), "cuda", MX.group)
        saved_key = "x"
    else:  # the sweep's A operand for input 3
        first3 = quantize(make_input(128, 256, input_seed(shape, MX.tag() + "|a", 3), input_kind(3), "cuda",
                                     MX.group), MX).packed
        saved_key = "a_packed"
    cfgs = _small_configs(backend, fam, MX, 2)

    def corrupt_on_input_3(cfg, inputs, result):
        first = inputs[0] if fam == "quant" else inputs[0].packed
        if cfg == cfgs[1] and torch.equal(first, first3):
            if fam == "quant":
                result[0].packed[0, 0] ^= 1          # flip one bit of the codes
            else:
                # one wrong element, large next to the whole output (input 3 spans ~1e25, so a
                # small absolute change is within rounding there)
                out = result[0]
                out[0, 0] += 4 * out.float().abs().max().to(out.dtype) + 1
        return result

    out = str(tmp_path / "t.csv")
    sweep(fam, MX, [shape], cfgs, device_info(), out, SweepOptions(reps=4, warmup=1),
          backend=_patched(backend, after=corrupt_on_input_3))
    df = pd.read_csv(out).set_index("config")
    good, bad = cfgs[0].key(), cfgs[1].key()
    assert df.loc[good, "status"] == "ok" and df.loc[good, "check_seeds"] == 10
    assert df.loc[bad, "status"] == "wrong" and "input 3 (bf16_bits)" in df.loc[bad, "detail"]
    saved = list((tmp_path / "failures").glob("*.pt"))
    assert len(saved) == 1
    blob = torch.load(saved[0])
    assert blob["index"] == 3 and blob["configs"] == [bad]
    assert torch.equal(blob["inputs"][saved_key], first3.cpu())


class _ColdTelemetry:
    """Idle (P8, 220 MHz) for the first `cold` readings, then P1 at 2600 MHz."""

    def __init__(self, cold):
        self.n, self.cold = 0, cold

    def sample(self):
        self.n += 1
        cold = self.n <= self.cold
        return {"sm_clock_mhz": 220 if cold else 2600, "mem_clock_mhz": 14000, "temp_c": 50, "power_w": 30.0,
                "throttle": 0, "pstate": 8 if cold else 1}


@gpu
def test_warm_up_waits_for_the_gpu_to_leave_idle(tmp_path, backend):
    from fp4cost.harness.device import device_info
    from fp4cost.harness.sweep import SweepOptions, sweep
    b, dev, fam = backend, device_info(), _family(backend)
    cfgs = _small_configs(b, fam, MX, 2)
    out = str(tmp_path / "t.csv")
    tel = _ColdTelemetry(cold=5)
    sweep(fam, MX, [SHAPES[fam]], cfgs, dev, out,
          SweepOptions(reps=4, warmup=1, warmup_min_s=0, check_seeds=1), backend=b, telemetry=tel)
    df = pd.read_csv(out)
    assert (df["block_pstate_max"] == 1).all() and (df["block_clock_min"] == 2600).all()  # timed warm
    assert (df["attempt"] == 1).all() and tel.n >= 6
    assert (df["sm_clock_max_mhz"] == dev.max_sm_clock_mhz).all()


def test_clock_floor_rejects_idle_clocks_even_when_the_whole_run_is_idle():
    from fp4cost.analysis import CLOCK_FLOOR, block_invalid
    bad, note = block_invalid(0, 247, 247, 3090)  # quick sweep: median and min both idle
    assert bad and "max 3090" in note
    assert not block_invalid(0, 2512, 2520, 3090)[0]  # hot, sustained load: normal
    assert CLOCK_FLOOR * 3090 < 2400  # well below the hot sustained clock
    assert block_invalid(0, 1800, 1800, 3090)[0]  # stuck partway up the ramp


# ------------------------------------------------------------------ CUPTI timing

@gpu
def test_cupti_attributes_kernels_to_each_sample():
    from fp4cost.harness.timing import L2Flusher, time_samples
    a = torch.randn(1 << 20, device="cuda")
    one = lambda: a.mul_(1.0)                       # noqa: E731  one kernel
    two = lambda: (a.mul_(1.0), a.add_(0.0))        # noqa: E731  two kernels
    seen = []
    out = time_samples([one, two, one, two], L2Flusher(32 << 20), after_each=seen.append)
    assert seen == [0, 1, 2, 3]
    assert [s.n_kernels for s in out] == [1, 2, 1, 2]  # the flush between samples is never counted
    assert all(0 < s.kernel_us < s.event_us for s in out)
    assert out[1].kernel_us > out[0].kernel_us
    fallback = time_samples([one, one], None, use_cupti=False)
    assert all(s.n_kernels == -1 and s.kernel_us != s.kernel_us and s.event_us > 0 for s in fallback)


@gpu
def test_lean_attribution_matches_function_events_exactly():
    """D44: reading raw Kineto events must give the same events and the same per-sample sums,
    bit for bit, as prof.events(), with real Triton GEMM launches (they bypass torch's operators)."""
    from torch.profiler import ProfilerActivity, profile, record_function

    from fp4cost.harness import timing as tm
    from fp4cost.harness.device import device_info
    from fp4cost.harness.sweep import _setup_gemm
    be, dev = get_backend("triton"), device_info()
    recipe = Recipe("mxfp4", "rn", 0, "ocp")
    run, _check, _meta, _grid = _setup_gemm(be, "gemm", {"M": 16, "N": 512, "K": 512, "source": "t"},
                                            recipe, dev, 0)
    cfgs = be.config_space("gemm", recipe)[:3]
    flush = tm.L2Flusher(32 << 20)
    for c in cfgs:
        run(c)
    n = 60
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        for i in range(n):
            flush()
            with record_function(f"{tm._RANGE}{i}"):
                run(cfgs[i % len(cfgs)])
            torch.cuda.synchronize()
    lean, full = tm._device_events_kineto(prof), tm._device_events_fe(prof)
    assert lean is not None and lean == full
    a = tm._attribute_kernels(prof, n)
    b = tm._attribute_kernels(prof, n, device_events=tm._device_events_fe)
    assert a == b and all(k[1] == 1 for k in a)


@gpu
@pytest.mark.parametrize("timer", ["cupti", "events"])
@pytest.mark.parametrize("family", ["quant", "gemm"])
def test_sweep_records_timer_and_kernels_per_call(tmp_path, backend, family, timer):
    from fp4cost.harness.device import device_info
    from fp4cost.harness.sweep import SweepOptions, sweep
    _need(backend, family)
    b = backend
    assert b.name in KERNELS_PER_CALL, f"declare kernels per call for {b.name} in KERNELS_PER_CALL"
    cfgs = _small_configs(b, family, NV, 2)
    out = str(tmp_path / "t.csv")
    sweep(family, NV, [SHAPES[family]], cfgs, device_info(), out,
          SweepOptions(reps=4, warmup=1, warmup_min_s=0, check_seeds=1, timer=timer), backend=b)
    df = pd.read_csv(out)
    assert (df["timer"] == timer).all()
    if timer == "cupti":
        # NVFP4: the GEMM's alpha and the quantizer's global scale are precomputed, so a timed
        # call launches only the backend's own kernels
        assert (df["kernels_per_call"] == KERNELS_PER_CALL[b.name][family]).all()
        assert (df["median_us"] < df["median_event_us"]).all()
    else:
        assert (df["median_us"] == df["median_event_us"]).all()


def _raising_backend(b, cfgs, errors):
    """b with launches that raise errors[i] for cfgs[i]; other configs run normally."""
    table = dict(zip(cfgs, errors))

    def before(cfg):
        if cfg in table:
            raise table[cfg]

    return _patched(b, before=before)


@gpu
def test_sweep_records_failing_configs_and_keeps_going(tmp_path, backend):
    """Compile errors, out-of-resources, OOM and runtime errors become CSV rows with a status;
    the healthy config is timed on every shape and the sweep finishes."""
    from triton.runtime.errors import OutOfResources
    from fp4cost.harness.device import device_info
    from fp4cost.harness.sweep import SweepOptions, sweep
    fam = _family(backend)
    cfgs = _small_configs(backend, fam, MX, 5)
    errors = [AssertionError("K=256 not divisible by BLOCK_K"), OutOfResources(120000, 101376, "shared memory"),
              torch.cuda.OutOfMemoryError("CUDA out of memory. Tried to allocate 2.00 GiB"),
              RuntimeError("some launch failure")]
    b = _raising_backend(backend, cfgs[1:], errors)
    shapes = [SHAPES[fam], {**SHAPES[fam], "M": 256}]
    out = str(tmp_path / "t.csv")
    sweep(fam, MX, shapes, cfgs, device_info(), out, SweepOptions(reps=4, warmup=1, warmup_min_s=0), backend=b)
    df = pd.read_csv(out)
    assert len(df) == 2 * 5 and df["shape_M"].nunique() == 2                 # every (shape, config) has a row
    by = df.groupby("config")
    want = {cfgs[0].key(): "ok", cfgs[1].key(): "not_applicable", cfgs[2].key(): "compile_error",
            cfgs[3].key(): "runtime_error", cfgs[4].key(): "runtime_error"}
    for key, status in want.items():
        assert (by.get_group(key)["status"] == status).all(), key
    good = df[df["config"] == cfgs[0].key()]
    assert good["median_us"].notna().all() and (good["median_us"] > 0).all()
    bad = df[df["status"] != "ok"]
    assert bad["median_us"].isna().all()                                    # failed configs are never timed
    assert df.loc[df["config"] == cfgs[2].key(), "detail"].str.startswith("OutOfResources").all()
    assert df.loc[df["config"] == cfgs[3].key(), "detail"].str.startswith("OutOfMemoryError").all()


@gpu
def test_sweep_stops_cleanly_when_cuda_context_is_lost(tmp_path, monkeypatch, backend):
    """An illegal memory access poisons the CUDA context: the sweep must stop with a clear error
    instead of marking every later config as a runtime error."""
    from fp4cost.harness import sweep as S
    from fp4cost.harness.device import device_info
    fam = _family(backend)
    cfgs = _small_configs(backend, fam, MX, 3)
    b = _raising_backend(backend, cfgs[1:2], [RuntimeError("CUDA error: an illegal memory access was encountered")])
    monkeypatch.setattr(S, "_cuda_alive", lambda: False)                  # simulate the dead context
    out = tmp_path / "t.csv"
    shape = SHAPES[fam]
    opts = S.SweepOptions(reps=4, warmup=1, warmup_min_s=0)
    with pytest.raises(S.CudaContextLost, match=cfgs[1].key()):
        S.sweep(fam, MX, [shape], cfgs, device_info(), str(out), opts, backend=b)
    df = pd.read_csv(out)
    # only the crash is recorded: configs that never ran get no row (decision D28)
    assert list(df["config"]) == [cfgs[1].key()]
    assert df["status"].iloc[0] == "runtime_error" and df["detail"].iloc[0].startswith(S.CONTEXT_LOST)

    # restart (healthy context): the remaining configs run, the crashing one is not retried
    monkeypatch.setattr(S, "_cuda_alive", lambda: True)
    S.sweep(fam, MX, [shape], cfgs, device_info(), str(out), opts, backend=backend)
    df = pd.read_csv(out).set_index("config")
    assert sorted(df.index) == sorted(c.key() for c in cfgs) and df.index.is_unique   # one row per config
    assert df.loc[cfgs[1].key(), "detail"].startswith(S.CONTEXT_LOST)
    assert (df.drop(index=cfgs[1].key())["status"] == "ok").all()

    # a third call finds the shape done
    S.sweep(fam, MX, [shape], cfgs, device_info(), str(out), opts, backend=backend)
    assert len(pd.read_csv(out)) == 3


@gpu
def test_sweep_resumes_past_two_crashing_configs(tmp_path, monkeypatch, backend):
    from fp4cost.harness import sweep as S
    from fp4cost.harness.device import device_info
    fam = _family(backend)
    cfgs = _small_configs(backend, fam, MX, 3)
    shape = SHAPES[fam]
    opts = S.SweepOptions(reps=4, warmup=1, warmup_min_s=0)
    out = str(tmp_path / "t.csv")
    alive = {"v": False}
    monkeypatch.setattr(S, "_cuda_alive", lambda: alive["v"])
    boom = RuntimeError("CUDA error: an illegal memory access was encountered")
    # every config but the first would crash; each run records one crash and stops
    b = _raising_backend(backend, cfgs[1:], [boom, boom])
    for _ in range(2):
        with pytest.raises(S.CudaContextLost):
            S.sweep(fam, MX, [shape], cfgs, device_info(), out, opts, backend=b)
    alive["v"] = True
    S.sweep(fam, MX, [shape], cfgs, device_info(), out, opts, backend=b)
    df = pd.read_csv(out).set_index("config")
    assert df.index.is_unique and len(df) == 3
    assert df.loc[cfgs[0].key(), "status"] == "ok"
    assert all(df.loc[c.key(), "detail"].startswith(S.CONTEXT_LOST) for c in cfgs[1:])


@gpu
def test_retime_lost_times_only_the_lost_config_once(tmp_path, monkeypatch, backend):
    """D48: --retime-lost times a config that killed the CUDA context, alone, at attempt 3, once;
    the analysis then has one ok row per config on the shape."""
    from fp4cost.harness import sweep as S
    from fp4cost.harness.device import device_info
    from fp4cost.analysis import LOST_RETIME_ATTEMPT, apply_clock_rule
    fam = _family(backend)
    cfgs = _small_configs(backend, fam, MX, 3)
    shape = SHAPES[fam]
    opts = S.SweepOptions(reps=4, warmup=1, warmup_min_s=0)
    out = str(tmp_path / "t.csv")
    alive = {"v": False}
    monkeypatch.setattr(S, "_cuda_alive", lambda: alive["v"])
    b = _raising_backend(backend, cfgs[1:2], [RuntimeError("CUDA error: the launch timed out and was terminated")])
    with pytest.raises(S.CudaContextLost):
        S.sweep(fam, MX, [shape], cfgs, device_info(), out, opts, backend=b)
    alive["v"] = True
    # nothing to re-time while the shape is not done
    S.sweep(fam, MX, [shape], cfgs, device_info(), out, S.SweepOptions(reps=4, warmup=1, warmup_min_s=0,
                                                                       retime_lost=True), backend=backend)
    assert len(pd.read_csv(out)) == 1
    S.sweep(fam, MX, [shape], cfgs, device_info(), out, opts, backend=backend)    # the shape finishes
    assert len(pd.read_csv(out)) == 3
    lost = S.SweepOptions(reps=4, warmup=1, warmup_min_s=0, retime_lost=True)
    S.sweep(fam, MX, [shape], cfgs, device_info(), out, lost, backend=backend)
    df = pd.read_csv(out)
    new = df[df["attempt"] == LOST_RETIME_ATTEMPT]
    assert list(new["config"]) == [cfgs[1].key()] and (new["status"] == "ok").all() and new["n"].iloc[0] == 4
    used = apply_clock_rule(df).set_index("config")
    assert sorted(used.index) == sorted(c.key() for c in cfgs) and (used["status"] == "ok").all()
    # once only, and a normal sweep call still finds the shape done
    S.sweep(fam, MX, [shape], cfgs, device_info(), out, lost, backend=backend)
    S.sweep(fam, MX, [shape], cfgs, device_info(), out, opts, backend=backend)
    assert len(pd.read_csv(out)) == 4


@gpu
def test_sweep_continues_after_a_recoverable_runtime_error(tmp_path, monkeypatch, backend):
    from fp4cost.harness import sweep as S
    from fp4cost.harness.device import device_info
    fam = _family(backend)
    cfgs = _small_configs(backend, fam, MX, 3)
    b = _raising_backend(backend, cfgs[1:2], [RuntimeError("recoverable")])
    calls = []
    monkeypatch.setattr(S, "_cuda_alive", lambda: calls.append(1) or True)
    out = str(tmp_path / "t.csv")
    S.sweep(fam, MX, [SHAPES[fam]], cfgs, device_info(), out,
            S.SweepOptions(reps=4, warmup=1, warmup_min_s=0), backend=b)
    df = pd.read_csv(out).set_index("config")
    assert calls and df.loc[cfgs[1].key(), "status"] == "runtime_error"
    assert (df.drop(index=cfgs[1].key())["status"] == "ok").all()


def test_cuda_alive_on_a_healthy_context():
    from fp4cost.harness.sweep import _cuda_alive
    assert _cuda_alive()


def test_quantize_seed_drives_stochastic_rounding(backend):
    # Backend.quantize(seed=...): same seed, same codes; another seed, other codes
    _need(backend, "quant")
    rec = Recipe("mxfp4", "sr", 0, "ocp")
    space = backend.config_space("quant", rec)
    if not space:
        pytest.skip(f"{backend.name} has no stochastic-rounding quantizer")
    cfg = space[0]
    x = torch.randn(128, 512, device="cuda", dtype=torch.bfloat16)

    def run(seed):
        q = torch.empty((128, 256), dtype=torch.uint8, device="cuda")
        s = torch.empty((128, 512 // rec.group), dtype=torch.uint8, device="cuda")
        out, _ = backend.quantize(x, rec, cfg, global_scale=None, out=(q, s), rot=None, seed=seed)
        return out.packed.clone()

    assert torch.equal(run(1), run(1))
    assert not torch.equal(run(1), run(2))


@gpu
@pytest.mark.parametrize("family", ["quant", "gemm"])
def test_sweep_catches_a_tile_left_unwritten_after_a_correct_config(tmp_path, backend, family):
    # The output buffers are shared by all configs of a shape. Without poisoning, a config that
    # never writes a tile would pass on the correct values the previous config left there (D32).
    from fp4cost.harness.device import device_info
    from fp4cost.harness.sweep import SweepOptions, sweep
    _need(backend, family)
    good, bad = _small_configs(backend, family, MX, 2)
    region = (slice(0, 16), slice(0, 16))
    out = str(tmp_path / "t.csv")
    sweep(family, MX, [SHAPES[family]], [good, bad], device_info(), out,
          SweepOptions(reps=2, warmup=1, check_seeds=1), backend=_leaves_unwritten(backend, bad, region))
    df = pd.read_csv(out).set_index("config")
    assert df.loc[good.key(), "status"] == "ok"
    assert df.loc[bad.key(), "status"] == "wrong", df.loc[bad.key(), "detail"]


@gpu
def test_sweep_checks_gemm_rows_past_the_first_256(tmp_path, backend):
    # a wrong tile in the last rows of a 512-row output: the check used to cover rows 0-255 only
    from fp4cost.harness.device import device_info
    from fp4cost.harness.sweep import SweepOptions, sweep
    _need(backend, "gemm")
    good, bad = _small_configs(backend, "gemm", MX, 2)

    def corrupt_last_rows(cfg, inputs, result):
        if cfg == bad:
            o = result[0]
            o[-16:, :16] += 4 * o.float().abs().max().to(o.dtype) + 1
        return result

    out = str(tmp_path / "t.csv")
    sweep("gemm", MX, [{"M": 512, "N": 128, "K": 256, "source": "llama8b_test"}], [good, bad], device_info(), out,
          SweepOptions(reps=2, warmup=1, check_seeds=1), backend=_patched(backend, after=corrupt_last_rows))
    df = pd.read_csv(out).set_index("config")
    assert df.loc[good.key(), "status"] == "ok"
    assert df.loc[bad.key(), "status"] == "wrong", df.loc[bad.key(), "detail"]



# ------------------------------------------------------------------ process isolation (D44)

@gpu
def test_sweep_max_shapes_times_one_shape_per_call_and_carries_t_base(tmp_path, backend):
    from fp4cost.harness.device import device_info
    from fp4cost.harness.sweep import SweepOptions, remaining_shapes, sweep
    fam = _family(backend, ("gemm", "quant"))
    _need(backend, fam)
    shapes = [SHAPES[fam], {**SHAPES[fam], "M": 256}]
    cfgs, dev, out = _small_configs(backend, fam, MX, 1), device_info(), str(tmp_path / "t.csv")
    thermal = tmp_path / "thermal.json"
    thermal.write_text('{"base": 1}')  # colder than any real reading: must be kept, not replaced
    opts = SweepOptions(reps=4, warmup=1, warmup_min_s=0, cooldown=False, max_shapes=1,
                        thermal_file=str(thermal))
    assert remaining_shapes(out, backend, fam, MX.tag(), shapes) == 2
    sweep(fam, MX, shapes, cfgs, dev, out, opts, backend=backend)
    assert remaining_shapes(out, backend, fam, MX.tag(), shapes) == 1
    df = pd.read_csv(out)
    assert len(df) == 1 and (df["temp_base"].isin([1, -1])).all()  # -1 only without NVML
    sweep(fam, MX, shapes, cfgs, dev, out, opts, backend=backend)
    assert remaining_shapes(out, backend, fam, MX.tag(), shapes) == 0 and len(pd.read_csv(out)) == 2
    sweep(fam, MX, shapes, cfgs, dev, out, opts, backend=backend)  # nothing left: no new rows
    assert len(pd.read_csv(out)) == 2


@gpu
def test_run_spread_runs_each_shape_in_its_own_process(tmp_path):
    import subprocess
    import sys
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    out = tmp_path / "q.csv"
    r = subprocess.run([sys.executable, os.path.join(root, "scripts", "run_spread.py"), "--family", "quant",
                        "--recipes", "mxfp4-rn", "--quick", "--max-configs", "2", "--reps", "4", "--no-cooldown",
                        "--out", str(out)], capture_output=True, text=True, cwd=root)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    assert "one process per shape" in r.stdout
    df = pd.read_csv(out)
    n_shapes = len(df.drop_duplicates(["shape_M", "shape_K"]))
    assert n_shapes == 3 and r.stdout.count("of 3 left") + r.stdout.count("of 2 left") == 2


def test_shape_order_is_one_fixed_permutation_of_the_whole_list():
    """D44: the order does not depend on what is done; a fresh run keeps the single-process order."""
    import random

    from fp4cost.harness.sweep import shape_order
    from fp4cost.shapes import gemm_shapes
    shapes = gemm_shapes(36)
    old = list(shapes)
    random.Random(0).shuffle(old)          # the single-process sweep's order (fresh run, no subsample)
    assert shape_order(shapes, 0) == old
    assert shape_order(shapes, 0) == shape_order(list(shapes), 0)


def test_schedule_order_differs_between_blocks_and_ignores_process_history():
    """D44: two shapes (or two attempts) never share a sample order; the same block always gets
    the same order, whatever ran before it."""
    from fp4cost.harness.sweep import schedule_rng
    sched = list(range(2080)) * 30
    def order(shape, attempt=1, recipe=MX):
        s = list(sched)
        schedule_rng(0, recipe, shape, attempt).shuffle(s)
        return s
    a, b = {"M": 1, "N": 4096, "K": 4096}, {"M": 16, "N": 4096, "K": 4096}
    same = lambda x, y: sum(p == q for p, q in zip(x, y)) / len(x)  # noqa: E731
    assert order(a) == order(a)
    assert same(order(a), order(b)) < 0.01 and same(order(a), order(a, 2)) < 0.01
    assert same(order(a), order(a, recipe=NV)) < 0.01


def test_sidecar_files_never_replace_the_results_csv():
    import importlib.util
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    spec = importlib.util.spec_from_file_location("run_spread", os.path.join(root, "scripts", "run_spread.py"))
    rs = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rs)
    assert rs.sidecar("results/x.csv", "_device.json") == "results/x_device.json"
    for out in ("results/x", "results/x.tsv", "a.csv.d/x"):
        assert rs.sidecar(out, "_t.json") != out


@gpu
def test_sweep_skip_shapes_moves_on(tmp_path, backend):
    from fp4cost.harness.device import device_info
    from fp4cost.harness.sweep import SweepOptions, next_shape, sweep
    fam = _family(backend, ("gemm", "quant"))
    _need(backend, fam)
    shapes = [SHAPES[fam], {**SHAPES[fam], "M": 256}]
    cfgs, out = _small_configs(backend, fam, MX, 1), str(tmp_path / "t.csv")
    first = next_shape(out, backend, fam, MX.tag(), shapes, 0)
    key = tuple(int(first[k]) for k in ("M", "N", "K") if k in first)
    opts = SweepOptions(reps=4, warmup=1, warmup_min_s=0, cooldown=False, max_shapes=1, skip_shapes=(key,))
    sweep(fam, MX, shapes, cfgs, device_info(), out, opts, backend=backend)
    df = pd.read_csv(out)
    assert len(df) == 1 and int(df["shape_M"].iloc[0]) != first["M"]
    assert next_shape(out, backend, fam, MX.tag(), shapes, 0) is first   # still to do, without the skip
    assert next_shape(out, backend, fam, MX.tag(), shapes, 0, skip=(key,)) is None
