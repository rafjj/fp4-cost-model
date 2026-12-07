"""Kernel families A and B: BF16 -> FP4 quantization producer, optionally fused with a block Hadamard.

One Triton kernel covers both families; ``HAD`` = 0 is family A, 16/32 is family B.
Every launch parameter that changes performance but not numerics is a *knob*
(``QuantConfig``). Every parameter that changes numerics is part of the *recipe*
(``fp4cost.reference.Recipe``). Round-to-nearest output must be bitwise equal
to ``reference.quantize`` for any config.

Knobs exposed:
  BLOCK_M     rows handled by one program
  BLOCK_K     columns handled by one program (multiple of the group and Hadamard size)
  num_warps   warps per program
  LAYOUT      scale layout written (decision D41): "row" [M, K/G] or "swz", the swizzled
              128x4 atoms of cuBLASLt/CUTLASS/QuTLASS (see reference.SCALE_LAYOUTS). The GEMM
              must read the layout the quantizer wrote, so this is a pipeline-level choice.
Grid: (cdiv(M, BLOCK_M), K // BLOCK_K). The program count G drives the wave
structure on a 36-SM card; see ``fp4cost.features``.

Out of scope after the gate (no family passed; see README.md and
docs/decision-log.md), in the original plan and not started:
  * column-wise (transposed) output layout for Wgrad
  * the tensor-wide amax pass for NVFP4 (the kernel takes the global scale as input)
"""

from __future__ import annotations

import itertools
import math
from dataclasses import asdict, dataclass

import torch
import triton
import triton.language as tl

from ..reference import (QTensor, Recipe, apply_hadamard, nv_global_encode_scale, rotation_matrix, swz_numel,
                         swz_padded)


@dataclass(frozen=True)
class QuantConfig:
    BLOCK_M: int
    BLOCK_K: int
    num_warps: int
    LAYOUT: str = "row"

    def as_dict(self):
        return asdict(self)

    def key(self) -> str:
        # LAYOUT="row" keeps the key it had before the knob existed (D41)
        return f"m{self.BLOCK_M}_k{self.BLOCK_K}_w{self.num_warps}" + ("" if self.LAYOUT == "row" else f"_{self.LAYOUT}")


def quant_config_space(recipe: Recipe) -> list[QuantConfig]:
    """All configs worth trying. Illegal ones (too many registers, etc.) are filtered by the harness.

    Small BLOCK_K is kept on purpose (decision D30): with the row-major scale layout each CTA
    stores BLOCK_K / group bytes of scales per row (1 byte at BLOCK_K = 32 for MXFP4), so those
    configs pay for many narrow, partial-sector stores. That is a physical effect the models should
    see, not a reason to prune before measuring; it does make random-at-k a weaker baseline.
    Every config comes in both scale layouts (D41).
    """
    min_k = max(recipe.group, recipe.hadamard or 0, 32)
    out = []
    for bm, bk, w in itertools.product([1, 2, 4, 8, 16, 32, 64], [32, 64, 128, 256, 512, 1024], [1, 2, 4, 8, 16]):
        if bk < min_k:
            continue
        elems = bm * bk
        if elems < 32 * w:  # fewer elements than threads: wasteful, skip
            continue
        if elems > 32768:  # register pressure: very likely spills
            continue
        if recipe.hadamard and elems // recipe.hadamard < 16:  # tl.dot needs >= 16 rows
            continue
        for layout in QUANT_LAYOUTS:
            out.append(QuantConfig(bm, bk, w, layout))
    return out


QUANT_LAYOUTS = ("row", "swz")


DEFAULT_QUANT_CONFIG = QuantConfig(BLOCK_M=16, BLOCK_K=256, num_warps=4)


@triton.jit
def _quantize_kernel(
    x_ptr, q_ptr, s_ptr, gscale_ptr, rot_ptr,
    M, K, seed, inv_sqrt_had,
    stride_xm, stride_qm, stride_sm, CB,
    IS_NV: tl.constexpr,       # 0 = mxfp4, 1 = nvfp4
    GROUP: tl.constexpr,       # 32 or 16
    MX_CEIL: tl.constexpr,     # mxfp4 scale mode: 0 = ocp, 1 = ceil
    SR: tl.constexpr,          # stochastic rounding
    HAD: tl.constexpr,         # 0, 16, 32
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
    SWZ: tl.constexpr,         # scale layout: 0 = row-major, 1 = swizzled 128x4 atoms (D41)
):
    pid_m = tl.program_id(0)
    pid_k = tl.program_id(1)
    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rk = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)
    mask = (rm[:, None] < M) & (rk[None, :] < K)

    x = tl.load(x_ptr + rm[:, None] * stride_xm + rk[None, :], mask=mask, other=0.0)

    # ---- family B: block Hadamard as a TF32 tensor-core dot.
    # BF16 inputs and the +-1 entries of R are exact in TF32, so only the FP32
    # accumulation order can differ from the reference (rare 1-ulp ties).
    # (A BF16 dot would be faster on GPU, but the Triton CPU interpreter
    # miscomputes BF16 dots, and TF32 keeps one code path testable everywhere.)
    if HAD > 0:
        xb = tl.reshape(x.to(tl.float32), (BLOCK_M * BLOCK_K // HAD, HAD))
        ri = tl.arange(0, HAD)
        r = tl.load(rot_ptr + ri[:, None] * HAD + ri[None, :])
        xr = tl.dot(xb, r, input_precision="tf32", out_dtype=tl.float32)
        x = tl.reshape(xr, (BLOCK_M, BLOCK_K)) * inv_sqrt_had
    else:
        x = x.to(tl.float32)

    # ---- per-group amax
    xg = tl.reshape(x, (BLOCK_M, BLOCK_K // GROUP, GROUP))
    amax = tl.max(tl.abs(xg), axis=2)

    if IS_NV:
        gs = tl.load(gscale_ptr)
        s = tl.minimum(tl.math.div_rn(amax, 6.0) * gs, 448.0)
        s8 = s.to(tl.float8e4nv)
        sf = s8.to(tl.float32)
        enc = tl.where(sf > 0, tl.math.div_rn(gs + tl.zeros_like(sf), tl.where(sf > 0, sf, 1.0)), 0.0)
        scaled = xg * enc[:, :, None]
        scale_out = s8
    else:
        bits = amax.to(tl.int32, bitcast=True)
        e = ((bits >> 23) & 0xFF) - 127 - 2
        if MX_CEIL:
            e = tl.where((bits & 0x7FFFFF) > 0x400000, e + 1, e)
        e = tl.where(amax > 0, e, -126)
        e = tl.minimum(tl.maximum(e, -126), 126)
        inv = ((127 - e) << 23).to(tl.float32, bitcast=True)  # 2^-e, exact
        scaled = xg * inv[:, :, None]
        scale_out = (e + 127).to(tl.uint8)

    v = tl.reshape(scaled, (BLOCK_M, BLOCK_K))
    a = tl.abs(v)

    # ---- E2M1 encode (same comparisons as reference.e2m1_encode_rn / _sr)
    if SR:
        a = tl.minimum(a, 6.0)
        lo = ((a >= 0.5).to(tl.int32) + (a >= 1.0).to(tl.int32) + (a >= 1.5).to(tl.int32)
              + (a >= 2.0).to(tl.int32) + (a >= 3.0).to(tl.int32) + (a >= 4.0).to(tl.int32)
              + (a >= 6.0).to(tl.int32))
        lo_v = tl.where(lo <= 4, lo * 0.5, tl.where(lo == 5, 3.0, tl.where(lo == 6, 4.0, 6.0)))
        hi_v = tl.where(lo < 4, lo_v + 0.5, tl.where(lo == 4, 3.0, tl.where(lo == 5, 4.0, 6.0)))
        width = tl.where(hi_v > lo_v, hi_v - lo_v, 1.0)
        p_up = tl.where(hi_v > lo_v, (a - lo_v) / width, 0.0)
        offs = rm[:, None] * K + rk[None, :]
        u = tl.rand(seed, offs)
        code = lo + (u < p_up).to(tl.int32)
    else:
        code = ((a > 0.25).to(tl.int32) + (a >= 0.75).to(tl.int32) + (a > 1.25).to(tl.int32)
                + (a >= 1.75).to(tl.int32) + (a > 2.5).to(tl.int32) + (a >= 3.5).to(tl.int32)
                + (a > 5.0).to(tl.int32))
    code = code | ((v < 0).to(tl.int32) << 3)

    # ---- pack two codes per byte, even element in the low nibble
    pairs = tl.reshape(code, (BLOCK_M, BLOCK_K // 2, 2))
    lo_c, hi_c = tl.split(pairs)
    packed = (lo_c | (hi_c << 4)).to(tl.uint8)

    rkq = pid_k * (BLOCK_K // 2) + tl.arange(0, BLOCK_K // 2)
    tl.store(q_ptr + rm[:, None] * stride_qm + rkq[None, :], packed,
             mask=(rm[:, None] < M) & (rkq[None, :] < K // 2))
    rks = pid_k * (BLOCK_K // GROUP) + tl.arange(0, BLOCK_K // GROUP)
    s_mask = (rm[:, None] < M) & (rks[None, :] < K // GROUP)
    if SWZ:
        r = rm[:, None]
        c = rks[None, :]
        s_off = ((r // 128) * CB + c // 4) * 512 + (r % 32) * 16 + ((r // 32) % 4) * 4 + c % 4
        tl.store(s_ptr + s_off, scale_out, mask=s_mask)
    else:
        tl.store(s_ptr + rm[:, None] * stride_sm + rks[None, :], scale_out, mask=s_mask)


_ONES: dict = {}


def _ones(device) -> torch.Tensor:
    """A cached [1] FP32 tensor of 1.0 (the MXFP4 path's unused scale pointer). Allocating it per
    call would launch a fill kernel inside every timed call."""
    key = str(device)
    if key not in _ONES:
        _ONES[key] = torch.ones(1, device=device)
    return _ONES[key]


def quantize_triton(
    x: torch.Tensor,
    recipe: Recipe,
    config: QuantConfig = DEFAULT_QUANT_CONFIG,
    *,
    global_scale: torch.Tensor | None = None,
    seed: int = 0,
    hadamard_seed: int = 0,
    out: tuple[torch.Tensor, torch.Tensor] | None = None,
    rot: torch.Tensor | None = None,
):
    """Launch the quantizer. Returns (QTensor, compiled_kernel).

    ``out`` and ``rot`` let the benchmark harness preallocate buffers so that
    timing excludes allocation. ``global_scale`` is required for nvfp4 in the
    benchmark path (the amax pass is a separate kernel and measured separately).
    """
    assert x.dim() == 2 and x.stride(1) == 1
    m, k = x.shape
    g = recipe.group
    assert k % config.BLOCK_K == 0, f"K={k} not divisible by BLOCK_K={config.BLOCK_K}"
    assert config.BLOCK_K % g == 0
    if recipe.hadamard:
        assert config.BLOCK_K % recipe.hadamard == 0

    swz = config.LAYOUT == "swz"
    if out is None:
        q = torch.empty((m, k // 2), dtype=torch.uint8, device=x.device)
        s_dtype = torch.float8_e4m3fn if recipe.fmt == "nvfp4" else torch.uint8
        # swizzled: padding stays zero, written once here (allocation), never by the kernel
        s = (torch.zeros(swz_numel(m, k // g), dtype=torch.uint8, device=x.device).view(s_dtype) if swz
             else torch.empty((m, k // g), dtype=s_dtype, device=x.device))
    else:
        q, s = out
    assert q.dim() == 2 and q.stride(1) == 1, f"output q must have contiguous columns (stride {q.stride()})"
    if swz:
        assert s.dim() == 1 and s.is_contiguous() and s.numel() == swz_numel(m, k // g), \
            f"swizzled scales need a flat contiguous buffer of {swz_numel(m, k // g)} bytes"
    else:
        assert s.dim() == 2 and s.stride(1) == 1, f"output s must have contiguous columns (stride {s.stride()})"

    if recipe.fmt == "nvfp4" and global_scale is None:
        src = apply_hadamard(x, recipe.hadamard, hadamard_seed) if recipe.hadamard else x
        global_scale = nv_global_encode_scale(src)
    gs = global_scale if global_scale is not None else _ones(x.device)
    gs = gs.to(device=x.device, dtype=torch.float32)

    if recipe.hadamard and rot is None:
        rot = rotation_matrix(recipe.hadamard, hadamard_seed, x.device).contiguous()
    rot_arg = rot if rot is not None else gs  # dummy pointer when HAD == 0

    grid = (triton.cdiv(m, config.BLOCK_M), k // config.BLOCK_K)
    compiled = _quantize_kernel[grid](
        x, q, s, gs, rot_arg,
        m, k, seed, float(1.0 / math.sqrt(recipe.hadamard)) if recipe.hadamard else 1.0,
        x.stride(0), q.stride(0), s.stride(0) if not swz else 0, swz_padded(m, k // g)[1] // 4,
        IS_NV=int(recipe.fmt == "nvfp4"),
        GROUP=g,
        MX_CEIL=int(recipe.mx_scale == "ceil"),
        SR=int(recipe.rounding == "sr"),
        HAD=recipe.hadamard,
        BLOCK_M=config.BLOCK_M,
        BLOCK_K=config.BLOCK_K,
        SWZ=int(swz),
        num_warps=config.num_warps,
        num_stages=1,
    )
    qt = QTensor(q, s, recipe, gs if recipe.fmt == "nvfp4" else None, config.LAYOUT)
    return qt, compiled


def quant_bytes_moved(m: int, k: int, recipe: Recipe) -> int:
    """Compulsory DRAM traffic: read BF16 input, write packed codes + scales."""
    return m * k * 2 + m * k // 2 + m * (k // recipe.group)


def quant_grid_size(m: int, k: int, config: QuantConfig) -> int:
    return math.ceil(m / config.BLOCK_M) * (k // config.BLOCK_K)
