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
import os
import random
import time
import traceback
from dataclasses import dataclass

import torch

from .. import features
from ..backends import Backend
from ..kernels.gemm import gemm_bytes_moved, gemm_flops
from ..kernels.quantize import quant_bytes_moved
from ..reference import Recipe, apply_hadamard, dequantize, nv_global_encode_scale, quantize, rotation_matrix
from .device import DeviceInfo, Telemetry
from .timing import L2Flusher, Summary, time_once

DEVICE = "cuda"  # overridden only by the CPU smoke test


def _sync():
    if DEVICE == "cuda":
        torch.cuda.synchronize()


def _empty_cache():
    if DEVICE == "cuda":
        torch.cuda.empty_cache()


@dataclass
class SweepOptions:
    reps: int = 30
    warmup: int = 3
    l2: str = "cold"            # "cold" (flush before each sample) or "warm"
    seed: int = 0
    nvml_every: int = 10        # sample clocks/temp every N timed launches
    max_configs: int | None = None  # random subset of the config space, for quick runs


# --------------------------------------------------------------------------- #
# Correctness
# --------------------------------------------------------------------------- #

def check_quant(q, ref, x: torch.Tensor, recipe: Recipe) -> tuple[bool, str]:
    """RN: bitwise (Hadamard: <= 0.1% codes may differ from FP32 accumulation-order ties).
    SR: unbiased (small mean error) and close to the RN error level."""
    if recipe.rounding == "rn":
        bad = (q.packed != ref.packed).float().mean().item()
        bad_s = (q.scales.view(torch.uint8) != ref.scales.view(torch.uint8)).float().mean().item()
        tol = 1e-3 if recipe.hadamard else 0.0
        return (bad <= tol and bad_s <= tol), f"code_mismatch={bad:.2e} scale_mismatch={bad_s:.2e}"
    target = apply_hadamard(x.float(), recipe.hadamard) if recipe.hadamard else x.float()
    deq = dequantize(q)
    bias = ((deq - target).mean() / target.abs().mean()).abs().item()
    rel = ((deq - target).norm() / target.norm()).item()
    return (bias < 1e-2 and rel < 0.3), f"sr_bias={bias:.2e} sr_rel_err={rel:.3f}"


def check_gemm(c: torch.Tensor, ref_rows: torch.Tensor) -> tuple[bool, str]:
    got = c[: ref_rows.shape[0]].double()
    rel = ((got - ref_rows).norm() / ref_rows.norm().clamp_min(1e-30)).item()
    return rel < 1e-2, f"rel_err={rel:.2e}"


# --------------------------------------------------------------------------- #
# Per-family setup: returns (run(config), check(config) -> (ok, msg), meta, grid_of(config))
# --------------------------------------------------------------------------- #

def _setup_quant(backend: Backend, family: str, shape: dict, recipe: Recipe, dev: DeviceInfo):
    m, k = shape["M"], shape["K"]
    x = torch.randn(m, k, device=DEVICE, dtype=torch.bfloat16)
    x[: max(1, m // 64)] *= 20  # a few outlier rows, like real activations
    src = apply_hadamard(x, recipe.hadamard) if recipe.hadamard else x
    gs = nv_global_encode_scale(src) if recipe.fmt == "nvfp4" else None
    ref = quantize(x, Recipe(recipe.fmt, "rn", recipe.hadamard, recipe.mx_scale), global_scale=gs)
    q_buf = torch.empty((m, k // 2), dtype=torch.uint8, device=DEVICE)
    s_buf = torch.empty((m, k // recipe.group), device=DEVICE,
                        dtype=torch.float8_e4m3fn if recipe.fmt == "nvfp4" else torch.uint8)
    rot = rotation_matrix(recipe.hadamard, 0, DEVICE).contiguous() if recipe.hadamard else None

    def run(cfg):
        return backend.quantize(x, recipe, cfg, global_scale=gs, out=(q_buf, s_buf), rot=rot)

    def check(cfg):
        q, _ = run(cfg)
        _sync()
        return check_quant(q, ref, x, recipe)

    bytes_ = quant_bytes_moved(m, k, recipe)
    meta = {"bytes": bytes_, "flops": 0, "regime": features.l2_regime(bytes_, dev.l2_bytes)}
    grid = lambda cfg: backend.grid_size(family, shape, cfg)  # noqa: E731
    return run, check, meta, grid


def _setup_gemm(backend: Backend, family: str, shape: dict, recipe: Recipe, dev: DeviceInfo, check_rows: int = 256):
    m, n, k = shape["M"], shape["N"], shape["K"]
    a = quantize(torch.randn(m, k, device=DEVICE), recipe)
    b = quantize(torch.randn(n, k, device=DEVICE), recipe)
    rows = min(m, check_rows)
    a_sub = type(a)(a.packed[:rows], a.scales[:rows], a.recipe, a.global_scale)
    ref_rows = dequantize(a_sub).double() @ dequantize(b).double().T
    out = torch.empty((m, n), dtype=torch.bfloat16, device=DEVICE)

    def run(cfg):
        return backend.gemm(a, b, cfg, out=out)

    def check(cfg):
        c, _ = run(cfg)
        _sync()
        return check_gemm(c, ref_rows)

    bytes_ = gemm_bytes_moved(m, n, k, recipe.group)
    meta = {"bytes": bytes_, "flops": gemm_flops(m, n, k), "regime": features.l2_regime(bytes_, dev.l2_bytes)}
    grid = lambda cfg: backend.grid_size(family, shape, cfg)  # noqa: E731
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
):
    if family not in backend.families:
        raise ValueError(f"backend {backend.name!r} has no {family!r} kernels")
    fields = csv_fields(backend, family)
    rng = random.Random(opts.seed)
    telemetry = Telemetry()
    flusher = L2Flusher(dev.l2_bytes) if opts.l2 == "cold" else None
    devd = dev.as_dict()
    if opts.max_configs and len(configs) > opts.max_configs:
        configs = rng.sample(configs, opts.max_configs)

    write_header = not os.path.exists(out_csv)
    fh = open(out_csv, "a", newline="")
    writer = None

    done = _done_shapes(out_csv, fields, backend.name, family, recipe.tag())
    shapes = [s for s in shapes if _shape_key(s) not in done]
    if done:
        print(f"resuming: {len(done)} shapes already in {out_csv}, {len(shapes)} to go")
    rng.shuffle(shapes)
    for si, shape in enumerate(shapes):
        t0 = time.time()
        setup = _setup_quant if family in ("quant", "had_quant") else _setup_gemm
        try:
            run, check, meta, grid_of = setup(backend, family, shape, recipe, dev)
        except torch.cuda.OutOfMemoryError:
            print(f"[{si+1}/{len(shapes)}] {shape}: OOM building inputs, skipped")
            _empty_cache()
            continue

        # ---- pass 1: legality + correctness (the sm_120 legality map)
        status, detail, compiled = {}, {}, {}
        for cfg in configs:
            try:
                _, ck = run(cfg)
                ok, msg = check(cfg)
                status[cfg], detail[cfg], compiled[cfg] = ("ok" if ok else "wrong"), msg, ck
            except AssertionError as e:  # config does not tile this shape (e.g. K % BLOCK_K != 0)
                status[cfg], detail[cfg] = "not_applicable", str(e)[:160]
            except Exception as e:  # OutOfResources, compile errors, illegal launches
                name = type(e).__name__
                kind = "compile_error" if ("Resources" in name or "Compil" in name) else "runtime_error"
                status[cfg], detail[cfg] = kind, f"{name}: {str(e).splitlines()[0][:160] if str(e) else ''}"
                if kind == "runtime_error":
                    traceback.print_exc(limit=1)
                    _sync()

        legal = [c for c in configs if status[c] == "ok"]

        # ---- pass 2: timing, (config, rep) in random order
        for cfg in legal:
            for _ in range(opts.warmup):
                run(cfg)
        _sync()
        schedule = [cfg for cfg in legal for _ in range(opts.reps)]
        rng.shuffle(schedule)
        samples = {c: [] for c in legal}
        clocks = {c: [] for c in legal}
        last_tel = telemetry.sample()
        for i, cfg in enumerate(schedule):
            samples[cfg].append(time_once(lambda: run(cfg), flusher))
            if i % opts.nvml_every == 0:
                last_tel = telemetry.sample()
            clocks[cfg].append(last_tel)

        # ---- write rows
        for cfg in configs:
            row = {"backend": backend.name, "family": family, "recipe": recipe.tag(), **{f"shape_{k}": v for k, v in shape.items()},
                   "config": cfg.key(), **{f"cfg_{k}": v for k, v in cfg.as_dict().items()},
                   "status": status[cfg], "detail": detail[cfg], "l2_mode": opts.l2,
                   "bytes": meta["bytes"], "flops": meta["flops"], "regime": meta["regime"],
                   "gpu": dev.name, "capability": dev.capability, "sm_count": dev.sm_count}
            if status[cfg] == "ok":
                s = Summary.of(samples[cfg])
                ki = backend.kernel_info(compiled[cfg], cfg)
                occ = features.ctas_per_sm(ki.threads_per_cta // 32, ki.n_regs, max(ki.shared_bytes, 0), devd)
                wf = features.wave_features(grid_of(cfg), occ, dev.sm_count)
                tel = clocks[cfg]
                row.update(median_us=s.median_us, p10_us=s.p10_us, p90_us=s.p90_us, iqr_us=s.iqr_us, n=s.n,
                           median_a_us=s.median_a_us, median_b_us=s.median_b_us,
                           n_regs=ki.n_regs, n_spills=ki.n_spills, shared_bytes=ki.shared_bytes,
                           threads_per_cta=ki.threads_per_cta, **wf,
                           sm_clock_min=min(t["sm_clock_mhz"] for t in tel),
                           sm_clock_med=sorted(t["sm_clock_mhz"] for t in tel)[len(tel) // 2],
                           temp_max=max(t["temp_c"] for t in tel),
                           power_med=sorted(t["power_w"] for t in tel)[len(tel) // 2])
            if writer is None:
                writer = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
                if write_header:
                    writer.writeheader()
            writer.writerow(row)
        fh.flush()
        n_ok = len(legal)
        best = min((Summary.of(samples[c]).median_us for c in legal), default=float("nan"))
        print(f"[{si+1}/{len(shapes)}] {backend.name} {family} {recipe.tag()} {shape}: "
              f"{n_ok}/{len(configs)} legal, best {best:.1f} us, {time.time()-t0:.0f}s")
        del run, check
        _empty_cache()
    fh.close()


def _shape_key(shape: dict) -> tuple:
    return tuple(int(shape[k]) for k in ("M", "N", "K") if k in shape)


def _done_shapes(out_csv: str, fields: list[str], backend: str, family: str, recipe_tag: str) -> set:
    if not os.path.exists(out_csv):
        return set()
    done = set()
    with open(out_csv) as f:
        reader = csv.DictReader(f)
        if reader.fieldnames and reader.fieldnames != fields:
            raise SystemExit(f"{out_csv} was written with a different column set; appending would "
                             f"misalign columns. Write to a new file.")
        for r in reader:
            if r["backend"] == backend and r["family"] == family and r["recipe"] == recipe_tag:
                done.add(tuple(int(r[f"shape_{k}"]) for k in ("M", "N", "K") if f"shape_{k}" in r))
    return done


_COMMON = ["backend", "family", "recipe", "config", "status", "detail", "l2_mode", "bytes", "flops", "regime",
           "gpu", "capability", "sm_count", "median_us", "p10_us", "p90_us", "iqr_us", "n",
           "median_a_us", "median_b_us", "n_regs", "n_spills", "shared_bytes", "threads_per_cta",
           "G", "occ_ctas_per_sm", "slots", "waves", "tail_ctas",
           "tail_util", "wave_eff", "sm_clock_min", "sm_clock_med", "temp_max", "power_med"]
_SHAPE = {"quant": ["shape_M", "shape_K", "shape_source"], "had_quant": ["shape_M", "shape_K", "shape_source"],
          "gemm": ["shape_M", "shape_N", "shape_K", "shape_source"]}


def csv_fields(backend: Backend, family: str) -> list[str]:
    """CSV columns for one (backend, family): the shape and config columns differ between them."""
    cfg = [f"cfg_{k}" for k in backend.config_fields(family)]
    return _COMMON[:4] + _SHAPE[family] + cfg + _COMMON[4:]
