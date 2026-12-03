"""Sweep (shape x config) for one kernel family and recipe, with correctness checks.

For each shape:
  1. build inputs and the reference result once
  2. for each config: compile + run once, check correctness, record status
     (ok / compile_error / runtime_error / wrong) -- the legality map
  3. time all legal configs: (config, rep) pairs in a random order, L2 flushed
     before each sample in "cold" mode
  4. append one CSV row per (shape, config) to the output file

Rows are written as each shape finishes, so a crash or Ctrl-C loses at most one shape.

Kernels come from a backend (fp4cost.backends); inputs, the reference and the correctness
checks here are shared, so every backend is held to the same reference.
"""

from __future__ import annotations

import csv
import json
import os
import statistics
import random
import re
import time
import traceback
from dataclasses import dataclass

import pandas as pd
import torch

from .. import features
from ..analysis import CLOCK_FLOOR, CONTEXT_LOST, LOST_RETIME_ATTEMPT, clock_filter
from ..backends import Backend
from ..inputs import input_kind, input_seed, make_input
from ..kernels.gemm import gemm_bytes_moved, gemm_flops
from ..kernels.quantize import quant_bytes_moved
from ..reference import (Recipe, apply_hadamard, dequantize, nv_global_encode_scale, quantize, rotation_matrix,
                         swizzle_scales, swz_numel, to_layout)
from .device import DeviceInfo, Telemetry
from .timing import L2Flusher, Summary, time_samples

DEVICE = "cuda"  # overridden only by the CPU smoke test


def _sync():
    if DEVICE == "cuda":
        torch.cuda.synchronize()


def _empty_cache():
    if DEVICE == "cuda":
        torch.cuda.empty_cache()


class CudaContextLost(RuntimeError):
    """A kernel left the CUDA context unusable (e.g. an illegal memory access); nothing else can
    run in this process. The crashing config's row is in the CSV; restart to resume (decision D28)."""




def _cuda_alive() -> bool:
    """True if the CUDA context still runs work. Errors like an illegal address are sticky: every
    later call fails, so continuing would mark every remaining config as a runtime error."""
    if DEVICE != "cuda":
        return True
    try:
        torch.cuda.synchronize()
        return torch.ones(1, device="cuda").add_(1).item() == 2.0
    except Exception:
        return False


@dataclass
class SweepOptions:
    reps: int = 30
    warmup: int = 3
    l2: str = "cold"            # "cold" (flush before each sample) or "warm"
    seed: int = 0
    nvml_every: int = 1         # NVML reading every N timed launches (1: one per sample, for the clock rule)
    clock_locked_mhz: int = 0   # the -lgc value if clocks are locked (the clock rule's reference), else 0
    check_seeds: int = 10       # inputs each config is checked on (index 0 is also the timing input)
    warmup_min_s: float = 1.0   # keep the GPU busy at least this long before timing a shape...
    warmup_max_s: float = 10.0  # ...and until it leaves its low-power state, or this cap
    timer: str = "cupti"        # "cupti" (kernel durations, D17) or "events" (CUDA events)
    max_configs: int | None = None  # random subset of the config space, for quick runs
    flush: str = "clean"        # L2 flush in cold mode: "clean" (read pass, D33) or "dirty" (old zero_())
    # cooldown guard (D34): before a shape's warm-up, wait (idle) until the GPU is at or below
    # max(T_base + cooldown_margin_c, cooldown_floor_c), at most cooldown_max_s. T_base is the lowest
    # temperature read in the run so far (at the start of the run and before each shape).
    # Values from the cooling curve (5060 Ti, 2026-12-01): the die falls from ~72 C to ~55 C within
    # 1.5 s of the load stopping (it tracks power), then the heatsink takes 25-36 s to get within
    # 5 C of idle. A 60 C floor would be met in 0.5 s and wait for nothing, so there is none.
    cooldown: bool = True
    cooldown_margin_c: int = 5
    cooldown_floor_c: int = 0
    cooldown_max_s: float = 45.0
    # plateau (D46): stop waiting once the temperature fell less than this over the last window
    cooldown_plateau_s: float = 10.0
    cooldown_plateau_drop_c: int = 1
    # per-sample telemetry trace (D38 pilot): if set, each timing block also writes
    # <trace_dir>/<recipe>_<shape>_a<attempt>.csv, one row per sample in time order
    trace_dir: str | None = None
    # process isolation (D44): time at most this many new shapes in this call (None: all of them);
    # the re-timing pass runs only in the call that leaves no shape to do. run_spread.py runs
    # each shape in its own process this way, so memory the compiler and profiler never give
    # back is freed when the process exits.
    max_shapes: int | None = None
    # JSON file carrying T_base (the cooldown guard's lowest temperature, D34) from one process
    # of a run to the next; None keeps it in this process only.
    thermal_file: str | None = None
    # shape keys (M, N, K) or (M, K) left out of this call: shapes a process could not set up
    # (e.g. the input does not fit in GPU memory), so the next process moves on (D44)
    skip_shapes: tuple = ()
    # lost-config re-time (D48): instead of sweeping, time again, on their own, the configs that
    # killed the CUDA context on shapes that are otherwise done, once each, as attempt
    # LOST_RETIME_ATTEMPT. The analysis puts these rows in place of the lost rows (clock_filter).
    retime_lost: bool = False


# --------------------------------------------------------------------------- #
# Correctness
# --------------------------------------------------------------------------- #

def check_quant(q, ref, x: torch.Tensor, recipe: Recipe) -> tuple[bool, str]:
    """RN: bitwise (Hadamard: <= 0.1% codes may differ from FP32 accumulation-order ties).
    SR: unbiased (small mean error) and close to the RN error level."""
    if recipe.rounding == "rn":
        bad = (q.packed != ref.packed).float().mean().item()
        # compared in row-major order whatever layout the kernel wrote (D41)
        bad_s = (q.rowmajor_scales().view(torch.uint8) != ref.scales.view(torch.uint8)).float().mean().item()
        tol = 1e-3 if recipe.hadamard else 0.0
        return (bad <= tol and bad_s <= tol), f"code_mismatch={bad:.2e} scale_mismatch={bad_s:.2e}"
    target = apply_hadamard(x.float(), recipe.hadamard) if recipe.hadamard else x.float()
    deq = dequantize(q)
    bias = ((deq - target).mean() / target.abs().mean()).abs().item()
    rel = ((deq - target).norm() / target.norm()).item()
    return (bias < 1e-2 and rel < 0.3), f"sr_bias={bias:.2e} sr_rel_err={rel:.3f}"


# GEMM rows checked against the FP64 reference (decision D32): every row up to CHECK_ROWS, beyond
# that random rows in every CHECK_ROW_BLOCK-row block, so every output tile of every config has
# checked rows (16 is the smallest tile height: the FP4 mma is 16 rows tall).
CHECK_ROWS = 256
CHECK_ROW_BLOCK = 16


def gemm_check_rows(m: int, seed: int, min_rows: int = CHECK_ROWS, block: int = CHECK_ROW_BLOCK) -> torch.Tensor:
    """Sorted row indices to check in an M-row GEMM output: all rows if m <= min_rows, else at
    least one random row in every `block`-row block (the tail block included), and at least
    min_rows rows in total. Seeded, so a failure names rows that can be checked again."""
    if m <= min_rows:
        return torch.arange(m)
    n_blocks = -(-m // block)
    per = min(block, -(-min_rows // n_blocks))
    g = torch.Generator().manual_seed(seed)
    rows = []
    for b in range(n_blocks):
        size = min(block, m - b * block)
        rows.append(b * block + torch.randperm(size, generator=g)[: min(per, size)])
    return torch.cat(rows).sort().values


def check_gemm(c: torch.Tensor, ref_rows: torch.Tensor, abs_rows: torch.Tensor | None = None,
               k: int | None = None, rows: torch.Tensor | None = None) -> tuple[bool, str]:
    """Compare the kernel's output rows with the FP64 reference (decision D26).

    rows: the output rows that ref_rows / abs_rows belong to (gemm_check_rows); default the
    first ref_rows.shape[0] rows.

    Norm check: ||C - ref|| / ||ref|| < 1%. On its own it misses localised errors (one unwritten
    tile in a 256 x 28672 check passes), so with abs_rows = |A| @ |B|^T and K it also checks
    every element: |C - ref| <= 2^-7 |ref| + K * 2^-22 * abs_rows. FP4 products and their block
    scales are exact in FP32, so a correct kernel's error is FP32 accumulation (<= K * 2^-24 *
    abs_rows) plus the final BF16 rounding (<= 2^-8 |ref|, and it gets close: 0.8x of that was
    seen on real kernels). Both terms carry margin here (4x and 2x). A missing or misplaced
    element is off by about its whole value, far above either term.
    """
    got = (c[rows.to(c.device)] if rows is not None else c[: ref_rows.shape[0]]).double()
    err = got - ref_rows
    rel = (err.norm() / ref_rows.norm().clamp_min(1e-30)).item()
    msg = f"rel_err={rel:.2e}"
    ok = rel < 1e-2
    if abs_rows is not None:
        bound = 2.0 ** -7 * ref_rows.abs() + k * 2.0 ** -22 * abs_rows
        excess = err.abs() / bound.clamp_min(1e-300)
        bad = ~(err.abs() <= bound)                    # NaN counts as bad
        n_bad = int(bad.sum().item())
        msg += f", bad_elements={n_bad}, worst={excess.nan_to_num(float('inf')).max().item():.2f}x bound"
        if n_bad:
            r, col = (int(v) for v in bad.nonzero()[0])
            msg += f", first at ({int(rows[r]) if rows is not None else r}, {col})"
        ok = ok and n_bad == 0
    return ok, msg


# --------------------------------------------------------------------------- #
# Per-family setup: returns (run(config), check(config) -> (ok, msg), meta, grid_of(config))
# --------------------------------------------------------------------------- #

def _setup_quant(backend: Backend, family: str, shape: dict, recipe: Recipe, dev: DeviceInfo, index: int = 0):
    m, k = shape["M"], shape["K"]
    # SR is checked statistically, which only makes sense on Gaussian data: adversarial kinds are RN-only.
    kind = input_kind(index) if recipe.rounding == "rn" else "randn"
    x = make_input(m, k, input_seed(shape, recipe.tag(), index), kind, DEVICE, recipe.group)
    src = apply_hadamard(x, recipe.hadamard) if recipe.hadamard else x
    gs = nv_global_encode_scale(src) if recipe.fmt == "nvfp4" else None
    ref = quantize(x, Recipe(recipe.fmt, "rn", recipe.hadamard, recipe.mx_scale), global_scale=gs)
    q_buf = torch.empty((m, k // 2), dtype=torch.uint8, device=DEVICE)
    s_dtype = torch.float8_e4m3fn if recipe.fmt == "nvfp4" else torch.uint8
    # one scale buffer per layout (D41); the swizzled one is flat and padded
    s_bufs = {"row": torch.empty((m, k // recipe.group), device=DEVICE, dtype=s_dtype),
              "swz": torch.zeros(swz_numel(m, k // recipe.group), device=DEVICE, dtype=torch.uint8).view(s_dtype)}
    poison = {"row": ~ref.scales.view(torch.uint8), "swz": ~swizzle_scales(ref.scales).view(torch.uint8)}
    rot = rotation_matrix(recipe.hadamard, 0, DEVICE).contiguous() if recipe.hadamard else None

    def run(cfg):
        lay = getattr(cfg, "LAYOUT", "row")
        return backend.quantize(x, recipe, cfg, global_scale=gs, out=(q_buf, s_bufs[lay]), rot=rot)

    def check(cfg):
        # Poison the outputs first: every byte differs from the reference, so a region the kernel
        # never writes fails, instead of passing with an earlier config's correct output (D32).
        lay = getattr(cfg, "LAYOUT", "row")
        q_buf.copy_(~ref.packed)
        s_bufs[lay].view(torch.uint8).copy_(poison[lay])
        q, _ = run(cfg)
        _sync()
        return check_quant(q, ref, x, recipe)

    bytes_ = quant_bytes_moved(m, k, recipe)
    meta = {"bytes": bytes_, "flops": 0, "regime": features.l2_regime(bytes_, dev.l2_bytes)}
    grid = lambda cfg: backend.grid_size(family, shape, cfg)  # noqa: E731
    run.inputs = {"x": x, "global_scale": gs}
    return run, check, meta, grid


def _setup_gemm(backend: Backend, family: str, shape: dict, recipe: Recipe, dev: DeviceInfo, index: int = 0):
    m, n, k = shape["M"], shape["N"], shape["K"]
    kind = input_kind(index)
    a = quantize(make_input(m, k, input_seed(shape, recipe.tag() + "|a", index), kind, DEVICE, recipe.group), recipe)
    b = quantize(make_input(n, k, input_seed(shape, recipe.tag() + "|b", index), kind, DEVICE, recipe.group), recipe)
    rows = gemm_check_rows(m, input_seed(shape, recipe.tag() + "|rows", index))
    rows_dev = rows.to(a.packed.device)
    a_sub = type(a)(a.packed[rows_dev], a.scales[rows_dev], a.recipe, a.global_scale)
    da, db = dequantize(a_sub).double(), dequantize(b).double()
    ref_rows = da @ db.T
    abs_rows = da.abs_() @ db.abs_().T             # in place: db is ~1 GB in FP64 for gate_up
    del da, db
    out = torch.empty((m, n), dtype=torch.bfloat16, device=DEVICE)
    alpha = ((1.0 / (a.global_scale.float() * b.global_scale.float())).reshape(1)
             if recipe.fmt == "nvfp4" else None)

    # the same operands in every scale layout a config may read (D41); swizzling copies only scales
    ops = {"row": (a, b), "swz": (to_layout(a, "swz"), to_layout(b, "swz"))}

    def run(cfg):
        aa, bb = ops[getattr(cfg, "scale_layout", "row")]
        return backend.gemm(aa, bb, cfg, out=out, alpha=alpha)

    def check(cfg):
        out.fill_(float("nan"))     # poison: an output tile the kernel never writes fails (D32)
        c, _ = run(cfg)
        _sync()
        return check_gemm(c, ref_rows, abs_rows, k, rows=rows_dev)

    bytes_ = gemm_bytes_moved(m, n, k, recipe.group)
    meta = {"bytes": bytes_, "flops": gemm_flops(m, n, k), "regime": features.l2_regime(bytes_, dev.l2_bytes)}
    grid = lambda cfg: backend.grid_size(family, shape, cfg)  # noqa: E731
    run.inputs = {"a_packed": a.packed, "a_scales": a.scales, "b_packed": b.packed, "b_scales": b.scales,
                  "global_scale_a": a.global_scale, "global_scale_b": b.global_scale}
    return run, check, meta, grid


# --------------------------------------------------------------------------- #
# Main loop
# --------------------------------------------------------------------------- #

def sweep(
    family: str,
    recipe: Recipe,
    shapes: list[dict],
    configs: list,
    dev: DeviceInfo,
    out_csv: str,
    opts: SweepOptions = SweepOptions(),
    *,
    backend: Backend,
    telemetry: Telemetry | None = None,
):
    """Time every config on every shape, then re-time once any shape the clock rule rejects."""
    if family not in backend.families:
        raise ValueError(f"backend {backend.name!r} has no {family!r} kernels")
    fields = csv_fields(backend, family)
    rng = random.Random(opts.seed)
    telemetry = telemetry or Telemetry()
    flusher = L2Flusher(dev.l2_bytes, mode=opts.flush) if opts.l2 == "cold" else None
    thermal = {"base": telemetry.sample().get("temp_c", -1)}
    carried = _read_thermal(opts.thermal_file)
    if carried >= 0 and (thermal["base"] < 0 or carried < thermal["base"]):
        thermal["base"] = carried
    if opts.max_configs and len(configs) > opts.max_configs:
        configs = rng.sample(configs, opts.max_configs)
    if opts.retime_lost:
        _retime_lost(family, recipe, shapes, configs, dev, opts, backend, telemetry, flusher, out_csv, fields,
                     thermal)
        return

    # Shape order: one fixed random permutation of the whole shape list, and the shapes not done
    # yet in that order. A run split over processes (D44) or resumed after a crash therefore
    # keeps the order of an uninterrupted run, instead of reshuffling what is left each time:
    # reshuffling from the same seed follows the list order and lines up time of night with
    # shape families.
    done, crashed = _done_shapes(out_csv, fields, backend.name, family, recipe.tag())
    skip = {tuple(k) for k in opts.skip_shapes}
    todo = [s for s in shape_order(shapes, opts.seed) if _shape_key(s) not in done and _shape_key(s) not in skip]
    if done:
        print(f"resuming: {len(done)} shapes already in {out_csv}, {len(todo)} to go")
    ctx = dict(family=family, recipe=recipe, dev=dev, opts=opts, backend=backend,
               telemetry=telemetry, flusher=flusher, out_csv=out_csv, fields=fields,
               thermal=thermal)

    def runnable(shape):
        skip = crashed.get(_shape_key(shape), set())
        if skip:
            print(f"  {_shape_key(shape)}: skipping {len(skip)} config(s) that lost the CUDA context: {sorted(skip)}")
        return [c for c in configs if c.key() not in skip]

    batch = todo if opts.max_shapes is None else todo[:opts.max_shapes]
    for si, shape in enumerate(batch):
        label = f"{si + 1}/{len(batch)}" + (f" of {len(todo)} left" if len(batch) < len(todo) else "")
        _measure_shape(shape, attempt=1, label=label, configs=runnable(shape), **ctx)
        _write_thermal(opts.thermal_file, thermal)
    if len(batch) < len(todo):
        return  # shapes are left: a later call times them, and the last one re-times

    # ---- clock rule: re-time, once, every shape of this run that it rejects
    retime = _shapes_to_retime(out_csv, backend.name, family, recipe.tag(), dev.name, shapes)
    if retime:
        print(f"re-timing {len(retime)} shape(s) rejected by the clock rule")
    for si, (shape, why) in enumerate(retime):
        print(f"  {_shape_key(shape)}: {why}")
        _measure_shape(shape, attempt=2, label=f"retime {si + 1}/{len(retime)}", configs=runnable(shape), **ctx)


def _measure_shape(shape, *, attempt, label, family, recipe, configs, dev, opts, backend, telemetry, flusher,
                   out_csv, fields, thermal=None):
    t0 = time.time()
    setup = _setup_quant if family in ("quant", "had_quant") else _setup_gemm

    # ---- pass 1: legality + correctness on opts.check_seeds inputs (the sm_120 legality map).
    # One input at a time, so memory stays at one input; input 0 is kept for timing.
    status, detail, compiled = {}, {}, {}
    n_seeds = max(1, opts.check_seeds)
    pass1_t = []  # wall-clock of each input's pass: input 0 includes compiling every config (D38)
    for index in range(n_seeds):
        t_in = time.time()
        try:
            run_i, check_i, meta_i, grid_i = setup(backend, family, shape, recipe, dev, index)
        except torch.cuda.OutOfMemoryError:
            print(f"[{label}] {shape}: OOM building input {index}, skipped")
            _empty_cache()
            return
        if index == 0:
            run, meta, grid_of = run_i, meta_i, grid_i
        failed_here = []
        for cfg in configs:
            if status.get(cfg, "ok") != "ok":
                continue  # already failed on an earlier input, or illegal
            try:
                out, ck = run_i(cfg)
                ok, msg = check_i(cfg)
                if index == 0:
                    compiled[cfg] = ck
                if ok:
                    status[cfg], detail[cfg] = "ok", ""
                else:
                    status[cfg] = "wrong"
                    detail[cfg] = f"input {index} ({input_kind(index)}): {msg}"
                    failed_here.append(cfg)
            except AssertionError as e:  # config does not tile this shape (e.g. K % BLOCK_K != 0)
                status[cfg], detail[cfg] = "not_applicable", str(e)[:160]
            except Exception as e:  # OutOfResources, compile errors, illegal launches, OOM
                name = type(e).__name__
                kind = "compile_error" if ("Resources" in name or "Compil" in name) else "runtime_error"
                status[cfg], detail[cfg] = kind, f"{name}: {str(e).splitlines()[0][:160] if str(e) else ''}"
                if isinstance(e, torch.cuda.OutOfMemoryError):
                    _empty_cache()
                if kind == "runtime_error":
                    traceback.print_exc(limit=1)
                    if not _cuda_alive():
                        # record only the crash: configs that have not run get no row, so a restart
                        # runs them, and skips this one (decision D28)
                        crash = {**_row_base(backend, family, recipe, shape, cfg, opts, dev, attempt),
                                 "status": "runtime_error", "detail": f"{CONTEXT_LOST}: {detail[cfg]}",
                                 "bytes": meta_i["bytes"], "flops": meta_i["flops"], "regime": meta_i["regime"]}
                        _write_rows(out_csv, fields, [crash])
                        raise CudaContextLost(
                            f"[{label}] {shape}: config {cfg.key()} left the CUDA context unusable ({detail[cfg]}). "
                            f"Its row is in {out_csv}; restart the sweep to run the remaining configs.") from e
        if failed_here:
            path = _save_failure(out_csv, backend.name, family, recipe, shape, index, failed_here, detail, run_i)
            print(f"[{label}] {shape}: {len(failed_here)} config(s) wrong on input {index} "
                  f"({input_kind(index)}), saved {path}")
        del check_i
        if index > 0:
            del run_i
        _sync()
        pass1_t.append(time.time() - t_in)

    legal = [c for c in configs if status[c] == "ok"]
    for cfg in legal:
        detail[cfg] = f"checked on {n_seeds} inputs"

    # ---- pass 2: timing, (config, rep) in random order, one NVML reading per sample
    cool = _cool_down(telemetry, thermal if thermal is not None else {"base": -1}, opts) if legal else _NO_COOL
    for cfg in legal:
        for _ in range(opts.warmup):
            run(cfg)
    _sync()
    warm = _warm_up(run, legal, flusher, telemetry, opts, dev.max_sm_clock_mhz) if legal else {"s": 0.0, "ok": True}
    schedule = [cfg for cfg in legal for _ in range(opts.reps)]
    schedule_rng(opts.seed, recipe, shape, attempt).shuffle(schedule)
    readings = {c: [] for c in legal}
    tel = [telemetry.sample()]
    temp_timing_start = tel[0].get("temp_c", -1)
    in_order = []  # every reading, in time order: clock at the start vs the end of the block

    t_wall = []  # wall-clock at the end of each sample (for the trace and the loop time)

    def after_each(i):
        if i % opts.nvml_every == 0:
            tel[0] = telemetry.sample()
            in_order.append(tel[0])
        readings[schedule[i]].append(tel[0])
        t_wall.append(time.time())

    t_loop0 = time.time()
    timed = time_samples([(lambda c=cfg: run(c)) for cfg in schedule], flusher, after_each,
                         use_cupti=(opts.timer == "cupti"))
    t_done = time.time()
    loop_s = (t_wall[-1] - t_loop0) if t_wall else 0.0
    attrib_s = t_done - (t_wall[-1] if t_wall else t_loop0)  # profiler teardown + kernel attribution
    samples = {c: [] for c in legal}
    ev_samples = {c: [] for c in legal}
    n_kern = {c: set() for c in legal}
    cupti_ok = all(t.n_kernels > 0 for t in timed)
    for cfg, t in zip(schedule, timed):
        samples[cfg].append(t.kernel_us if cupti_ok else t.event_us)
        ev_samples[cfg].append(t.event_us)
        n_kern[cfg].add(t.n_kernels)
    timer_used = "cupti" if cupti_ok else "events"
    if opts.timer == "cupti" and not cupti_ok:
        print(f"[{label}] {shape}: CUPTI timing unavailable for this block, fell back to CUDA events")

    block = _clock_summary([t for c in legal for t in readings[c]])
    edges = _clock_edges(in_order)
    if opts.trace_dir and schedule:
        _write_trace(opts.trace_dir, recipe, shape, attempt, schedule, timed, t_wall, t_loop0, opts.nvml_every,
                     in_order)

    # ---- write rows
    devd = dev.as_dict()
    rows = []
    for cfg in configs:
        row = {"backend": backend.name, "family": family, "recipe": recipe.tag(),
               **{f"shape_{k}": v for k, v in shape.items()},
               "config": cfg.key(), **{f"cfg_{k}": v for k, v in cfg.as_dict().items()},
               "status": status[cfg], "detail": detail[cfg], "l2_mode": opts.l2,
               "bytes": meta["bytes"], "flops": meta["flops"], "regime": meta["regime"],
               "gpu": dev.name, "capability": dev.capability, "sm_count": dev.sm_count,
               "attempt": attempt, "clock_locked_mhz": opts.clock_locked_mhz, "check_seeds": n_seeds,
               "sm_clock_max_mhz": dev.max_sm_clock_mhz, "power_limit_w": dev.power_limit_w,
               "warmup_s": round(warm["s"], 2), "block_pstate_max": block["pstate_max"], "timer": timer_used,
               "block_throttle": block["throttle"], "block_clock_min": block["clock_min"],
               "block_clock_med": block["clock_med"], "block_clock_readings": block["n"],
               "block_clock_first": edges["first"], "block_clock_last": edges["last"],
               "flush_mode": opts.flush if opts.l2 == "cold" else "none",
               "temp_base": cool["base"], "cooldown_target_c": cool["target"], "temp_before_cooldown": cool["temp0"],
               "cooldown_s": round(cool["s"], 2), "cooldown_reached": cool["reached"],
               "cooldown_stop": cool["stop"], "temp_after_cooldown": cool["temp1"],
               "fan_pct_before_cooldown": cool["fan0"],
               "temp_timing_start": temp_timing_start,
               "pass1_first_s": round(pass1_t[0], 2) if pass1_t else 0.0,
               "pass1_rest_s": round(sum(pass1_t[1:]), 2), "timing_loop_s": round(loop_s, 2),
               "attrib_s": round(attrib_s, 2)}
        if status[cfg] == "ok":
            s = Summary.of(samples[cfg])
            ki = backend.kernel_info(compiled[cfg], cfg)
            occ = features.ctas_per_sm(ki.threads_per_cta // 32, ki.n_regs, max(ki.shared_bytes, 0), devd)
            wf = features.wave_features(grid_of(cfg), occ, dev.sm_count)
            mine = _clock_summary(readings[cfg])
            tl = readings[cfg]
            row.update(median_us=s.median_us, p10_us=s.p10_us, p90_us=s.p90_us, iqr_us=s.iqr_us, n=s.n,
                       median_a_us=s.median_a_us, median_b_us=s.median_b_us,
                       median_event_us=statistics.median(ev_samples[cfg]),
                       kernels_per_call=max(n_kern[cfg]) if len(n_kern[cfg]) == 1 else -1,
                       n_regs=ki.n_regs, n_spills=ki.n_spills, shared_bytes=ki.shared_bytes,
                       threads_per_cta=ki.threads_per_cta, **wf,
                       sm_clock_min=mine["clock_min"], sm_clock_med=mine["clock_med"],
                       throttle_reasons=mine["throttle"],
                       temp_max=max(t["temp_c"] for t in tl),
                       power_med=sorted(t["power_w"] for t in tl)[len(tl) // 2])
        rows.append(row)
    _write_rows(out_csv, fields, rows)
    best = min((Summary.of(samples[c]).median_us for c in legal), default=float("nan"))
    clock = f", clock min {block['clock_min']:.0f} MHz" if block["clock_min"] > 0 else ""
    print(f"[{label}] {backend.name} {family} {recipe.tag()} {shape}: "
          f"{len(legal)}/{len(configs)} legal, best {best:.1f} us{clock}, {time.time() - t0:.0f}s")
    del run
    _empty_cache()


def _write_trace(trace_dir, recipe, shape, attempt, schedule, timed, t_wall, t0, nvml_every, in_order):
    """One row per timed sample, in time order: what ran, its CUPTI time and kernel count, and the
    NVML reading taken after it (D38: the drift curve within a block, not just its two ends)."""
    os.makedirs(trace_dir, exist_ok=True)
    name = f"{recipe.tag()}_{'x'.join(map(str, _shape_key(shape)))}_a{attempt}"
    name = re.sub(r"[^A-Za-z0-9_.-]+", "_", name)
    cols = ["i", "t_s", "config", "kernel_us", "event_us", "n_kernels",
            "sm_clock_mhz", "temp_c", "power_w", "throttle", "pstate"]
    with open(os.path.join(trace_dir, name + ".csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(cols)
        for i, (cfg, t) in enumerate(zip(schedule, timed)):
            r = in_order[min(i // nvml_every, len(in_order) - 1)] if in_order else {}
            w.writerow([i, round(t_wall[i] - t0, 4) if i < len(t_wall) else "", cfg.key(),
                        t.kernel_us, t.event_us, t.n_kernels,
                        r.get("sm_clock_mhz", -1), r.get("temp_c", -1), r.get("power_w", -1),
                        r.get("throttle", -1), r.get("pstate", -1)])


def _row_base(backend, family, recipe, shape, cfg, opts, dev, attempt) -> dict:
    return {"backend": backend.name, "family": family, "recipe": recipe.tag(),
            **{f"shape_{k}": v for k, v in shape.items()},
            "config": cfg.key(), **{f"cfg_{k}": v for k, v in cfg.as_dict().items()},
            "l2_mode": opts.l2, "gpu": dev.name, "capability": dev.capability, "sm_count": dev.sm_count,
            "attempt": attempt, "clock_locked_mhz": opts.clock_locked_mhz, "sm_clock_max_mhz": dev.max_sm_clock_mhz,
            "power_limit_w": dev.power_limit_w}


def _write_rows(out_csv: str, fields: list[str], rows: list[dict]):
    write_header = not os.path.exists(out_csv)
    with open(out_csv, "a", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        if write_header:
            writer.writeheader()
        writer.writerows(rows)


def _warm_up(run, legal, flusher, telemetry, opts, max_clock) -> dict:
    """Keep the GPU busy with this shape's kernels until it is out of its low-power state.

    After ~15-30 s of compiling, the 5060 Ti sits in P8 at ~220 MHz and needs ~0.4 s of load
    to ramp up, longer than a small shape's whole timing burst. Runs at least warmup_min_s and
    until NVML reports P0-P2 and a clock above the floor, or warmup_max_s.
    """
    t0, i = time.time(), 0
    ok = False
    while True:
        for _ in range(8):
            if flusher is not None:
                flusher()
            run(legal[i % len(legal)])
            i += 1
        _sync()
        t = telemetry.sample()
        elapsed = time.time() - t0
        pstate_ok = t.get("pstate", -1) < 0 or t["pstate"] <= 2
        clock_ok = t.get("sm_clock_mhz", -1) <= 0 or max_clock <= 0 or t["sm_clock_mhz"] >= CLOCK_FLOOR * max_clock
        ok = pstate_ok and clock_ok
        if (elapsed >= opts.warmup_min_s and ok) or elapsed >= opts.warmup_max_s:
            return {"s": elapsed, "ok": ok}


_NO_COOL = {"base": -1, "target": -1, "temp0": -1, "temp1": -1, "fan0": -1, "s": 0.0, "reached": True,
            "stop": "no_nvml"}


def _cool_down(telemetry, thermal: dict, opts, dt: float = 0.5) -> dict:
    """Idle until the GPU is at or below the cooldown target, or until it stops cooling, or
    opts.cooldown_max_s (decisions D34, D46).

    The target is max(T_base + margin, floor), T_base the lowest temperature read in this run
    (thermal["base"], updated here). Plateau (D46): the 5060 Ti's fans stop below ~50 C, so after
    a load the card settles at a warm idle level above T_base + 5 and waiting longer changes
    nothing; the wait ends once the temperature has fallen less than cooldown_plateau_drop_c over
    the last cooldown_plateau_s. Every shape then starts from the target or that warm-idle level,
    instead of wherever the cap left it. "stop" says what ended the wait: target, plateau, cap,
    cool (already at target), off (guard disabled) or no_nvml. No-op without NVML.
    """
    r = telemetry.sample()
    t = r.get("temp_c", -1)
    if t is None or t < 0:
        return dict(_NO_COOL)
    if thermal.get("base", -1) < 0 or t < thermal["base"]:
        thermal["base"] = t
    base = thermal["base"]
    target = max(base + opts.cooldown_margin_c, opts.cooldown_floor_c)
    out = {"base": base, "target": target, "temp0": t, "temp1": t, "fan0": r.get("fan_pct", -1), "s": 0.0,
           "reached": t <= target, "stop": "cool" if t <= target else "off"}
    if not opts.cooldown or t <= target:
        return out
    t0 = time.time()
    hist = [(0.0, t)]  # (seconds since t0, temperature)
    out["stop"] = "cap"
    while time.time() - t0 < opts.cooldown_max_s:
        time.sleep(dt)
        t = telemetry.sample().get("temp_c", -1)
        now = time.time() - t0
        if t < 0:
            continue
        out["temp1"] = t
        if t <= target:
            out["reached"], out["stop"] = True, "target"
            break
        hist.append((now, t))
        past = [tp for (ts, tp) in hist if ts <= now - opts.cooldown_plateau_s]
        if past and past[-1] - t < opts.cooldown_plateau_drop_c:
            out["stop"] = "plateau"
            break
    out["s"] = time.time() - t0
    return out


def _clock_edges(in_order: list[dict], frac: float = 0.1) -> dict:
    """Median SM clock over the first and the last `frac` of a block's readings (at least one
    each): within-block drift, to decide whether long blocks need splitting (D34). -1 without NVML."""
    clocks = [r["sm_clock_mhz"] for r in in_order if r.get("sm_clock_mhz", -1) > 0]
    if not clocks:
        return {"first": -1, "last": -1}
    k = max(1, int(len(clocks) * frac))
    return {"first": statistics.median(clocks[:k]), "last": statistics.median(clocks[-k:])}


def _save_failure(out_csv, backend, family, recipe, shape, index, cfgs, detail, run) -> str:
    """Save the input that made configs fail, so the failure can be reproduced and debugged."""
    root = os.path.join(os.path.dirname(out_csv) or ".", "failures")
    os.makedirs(root, exist_ok=True)
    sk = "x".join(str(int(shape[k])) for k in ("M", "N", "K") if k in shape)
    path = os.path.join(root, f"{backend}_{family}_{recipe.tag()}_{sk}_input{index}.pt")
    torch.save({"backend": backend, "family": family, "recipe": recipe.tag(), "shape": shape, "index": index,
                "kind": input_kind(index), "seed": input_seed(shape, recipe.tag(), index),
                "configs": [c.key() for c in cfgs], "details": {c.key(): detail[c] for c in cfgs},
                "inputs": {k: (v.cpu() if torch.is_tensor(v) else v) for k, v in getattr(run, "inputs", {}).items()}},
               path)
    return path


def _clock_summary(readings: list[dict]) -> dict:
    """SM clock over every reading (min, median), the OR of throttle reasons, and the highest
    P-state. clock_min/clock_med are -1 when no clock reading exists (no NVML)."""
    reasons = 0
    for t in readings:
        if t.get("throttle", -1) > 0:
            reasons |= int(t["throttle"])
    busy = [t["sm_clock_mhz"] for t in readings
            if t.get("sm_clock_mhz", -1) > 0]
    busy.sort()
    known = any(t.get("throttle", -1) >= 0 for t in readings)
    pstates = [t["pstate"] for t in readings if t.get("pstate", -1) >= 0]
    return {"throttle": reasons if known else -1,
            "clock_min": busy[0] if busy else -1,
            "clock_med": busy[len(busy) // 2] if busy else -1,
            "n": len(busy), "pstate_max": max(pstates) if pstates else -1}


def _shapes_to_retime(out_csv, backend, family, recipe_tag, gpu, shapes) -> list[tuple[dict, str]]:
    """Shapes of this run whose only attempt the clock rule rejects."""
    if not os.path.exists(out_csv):
        return []
    df = pd.read_csv(out_csv)
    df = df[(df["backend"] == backend) & (df["family"] == family) & (df["recipe"] == recipe_tag) & (df["gpu"] == gpu)]
    if df.empty:
        return []
    f = clock_filter(df)
    bad = f[(~f["clock_valid"]) & (f["attempt"] == 1)]
    by_key = {_shape_key(s): s for s in shapes}
    out = []
    for _, r in bad.drop_duplicates([c for c in ("shape_M", "shape_N", "shape_K") if c in bad]).iterrows():
        key = tuple(int(r[f"shape_{k}"]) for k in ("M", "N", "K") if f"shape_{k}" in r and pd.notna(r[f"shape_{k}"]))
        shape = by_key.get(key) or {**{k: int(r[f"shape_{k}"]) for k in ("M", "N", "K")
                                       if f"shape_{k}" in r and pd.notna(r[f"shape_{k}"])},
                                    "source": r.get("shape_source", "")}
        out.append((shape, r["clock_note"]))
    return out


def shape_order(shapes: list[dict], seed: int) -> list[dict]:
    """The order a run times its shapes in: one fixed random permutation of the whole list
    (the same as the single-process sweep's order on a fresh run)."""
    order = list(shapes)
    random.Random(seed).shuffle(order)
    return order


def next_shape(out_csv, backend, family, recipe_tag, shapes, seed, skip=()) -> dict | None:
    """The shape a sweep call with max_shapes=1 would time next (None: nothing left)."""
    done, _ = _done_shapes(out_csv, csv_fields(backend, family), backend.name, family, recipe_tag)
    skip = {tuple(k) for k in skip}
    return next((s for s in shape_order(shapes, seed) if _shape_key(s) not in done | skip), None)


def schedule_rng(seed: int, recipe: Recipe, shape: dict, attempt: int) -> random.Random:
    """The RNG that orders a block's (config, rep) samples: seeded by the shape, recipe and attempt,
    so every block gets its own order whatever ran before it in the process (D44). A generator
    carried from shape to shape gave identical orders to shapes timed in separate processes, so
    the same configs would sit early (or late) in every block, and any drift within a block
    would bias them the same way on every shape."""
    return random.Random(f"{seed}|{recipe.tag()}|{'x'.join(map(str, _shape_key(shape)))}|a{attempt}")


def _read_thermal(path) -> int:
    """T_base carried in from an earlier process of this run (-1 if none)."""
    if not path or not os.path.exists(path):
        return -1
    with open(path) as f:
        return int(json.load(f).get("base", -1))


def _write_thermal(path, thermal: dict):
    if path:
        with open(path, "w") as f:
            json.dump({"base": thermal.get("base", -1)}, f)


def remaining_shapes(out_csv, backend, family, recipe_tag, shapes, skip=()) -> int:
    """Shapes of `shapes` with no row yet in out_csv and not skipped (what a resumed sweep would time)."""
    done, _ = _done_shapes(out_csv, csv_fields(backend, family), backend.name, family, recipe_tag)
    skip = {tuple(k) for k in skip}
    return sum(_shape_key(s) not in done | skip for s in shapes)


def _shape_key(shape: dict) -> tuple:
    return tuple(int(shape[k]) for k in ("M", "N", "K") if k in shape)


def _retime_lost(family, recipe, shapes, configs, dev, opts, backend, telemetry, flusher, out_csv, fields, thermal):
    """D48: time each lost config of a done shape once more, in a block of only the lost configs
    of that shape, through the normal path (checks, cooldown, warm-up, flush, CUPTI)."""
    todo = _lost_to_retime(out_csv, fields, backend.name, family, recipe.tag())
    by_cfg = {c.key(): c for c in configs}
    jobs = [(s, [by_cfg[c] for c in sorted(todo[_shape_key(s)]) if c in by_cfg])
            for s in shape_order(shapes, opts.seed) if _shape_key(s) in todo]   # the run's shape order
    jobs = [(s, cs) for s, cs in jobs if cs]
    print(f"lost-config re-time (D48): {sum(len(c) for _, c in jobs)} config(s) on {len(jobs)} shape(s)")
    ctx = dict(family=family, recipe=recipe, dev=dev, opts=opts, backend=backend, telemetry=telemetry,
               flusher=flusher, out_csv=out_csv, fields=fields, thermal=thermal)
    for si, (shape, cs) in enumerate(jobs):
        print(f"  {_shape_key(shape)}: {[c.key() for c in cs]}")
        _measure_shape(shape, attempt=LOST_RETIME_ATTEMPT, label=f"lost {si + 1}/{len(jobs)}", configs=cs, **ctx)
        _write_thermal(opts.thermal_file, thermal)


def _lost_to_retime(out_csv: str, fields: list[str], backend: str, family: str, recipe_tag: str) -> dict:
    """{shape key: configs} to re-time under D48: configs with a context-lost row on a shape that
    is done (it has rows that are not crash rows) and no lost-config re-time row yet."""
    done, _ = _done_shapes(out_csv, fields, backend, family, recipe_tag)
    if not done:
        return {}
    lost, tried = {}, set()
    with open(out_csv) as f:
        for r in csv.DictReader(f):
            if r["backend"] != backend or r["family"] != family or r["recipe"] != recipe_tag:
                continue
            key = tuple(int(r[f"shape_{k}"]) for k in ("M", "N", "K") if f"shape_{k}" in r)
            if r.get("attempt") and int(float(r["attempt"])) == LOST_RETIME_ATTEMPT:
                tried.add((key, r["config"]))
            elif r["detail"].startswith(CONTEXT_LOST):
                lost.setdefault(key, set()).add(r["config"])
    return {k: {c for c in cs if (k, c) not in tried} for k, cs in lost.items()
            if k in done and any((k, c) not in tried for c in cs)}


def _done_shapes(out_csv: str, fields: list[str], backend: str, family: str, recipe_tag: str) -> tuple[set, dict]:
    """(done, crashed). A shape is done once it has any row that is not a context-lost crash
    row. crashed maps each shape key to the configs that killed the CUDA context on it: they
    are never run again on that shape, and shapes with only crash rows are resumed without them."""
    if not os.path.exists(out_csv):
        return set(), {}
    done, crashed = set(), {}
    with open(out_csv) as f:
        reader = csv.DictReader(f)
        if reader.fieldnames and reader.fieldnames != fields:
            raise SystemExit(f"{out_csv} was written with a different column set; appending would "
                             f"misalign columns. Write to a new file.")
        for r in reader:
            if r["backend"] == backend and r["family"] == family and r["recipe"] == recipe_tag:
                key = tuple(int(r[f"shape_{k}"]) for k in ("M", "N", "K") if f"shape_{k}" in r)
                if r["detail"].startswith(CONTEXT_LOST):
                    crashed.setdefault(key, set()).add(r["config"])
                else:
                    done.add(key)
    return done, crashed


_COMMON = ["backend", "family", "recipe", "config", "status", "detail", "l2_mode", "bytes", "flops", "regime",
           "gpu", "capability", "sm_count", "median_us", "p10_us", "p90_us", "iqr_us", "n",
           "median_a_us", "median_b_us", "timer", "median_event_us", "kernels_per_call", "n_regs", "n_spills", "shared_bytes", "threads_per_cta",
           "G", "occ_ctas_per_sm", "slots", "waves", "tail_ctas",
           "tail_util", "wave_eff", "sm_clock_min", "sm_clock_med", "throttle_reasons", "temp_max", "power_med",
           "attempt", "clock_locked_mhz", "check_seeds", "sm_clock_max_mhz", "power_limit_w", "warmup_s",
           "block_pstate_max", "block_throttle", "block_clock_min", "block_clock_med",
           "block_clock_readings", "block_clock_first", "block_clock_last", "flush_mode", "temp_base",
           "cooldown_target_c", "temp_before_cooldown", "cooldown_s", "cooldown_reached", "temp_timing_start",
           "cooldown_stop", "temp_after_cooldown", "fan_pct_before_cooldown",
           "pass1_first_s", "pass1_rest_s", "timing_loop_s", "attrib_s"]
_SHAPE = {"quant": ["shape_M", "shape_K", "shape_source"], "had_quant": ["shape_M", "shape_K", "shape_source"],
          "gemm": ["shape_M", "shape_N", "shape_K", "shape_source"]}


def csv_fields(backend: Backend, family: str) -> list[str]:
    """CSV columns for one (backend, family): the shape and config columns differ between them."""
    cfg = [f"cfg_{k}" for k in backend.config_fields(family)]
    return _COMMON[:4] + _SHAPE[family] + cfg + _COMMON[4:]
