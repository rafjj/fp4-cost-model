"""Pure-PyTorch reference quantizers for MXFP4 and NVFP4.

This file is the ground truth for every kernel in the repo. It favours clarity
over speed and runs on CPU or GPU. The Triton kernels in ``fp4cost.kernels``
must match it bit-for-bit for round-to-nearest, and statistically for
stochastic rounding.

Conventions (shared with the kernels):

* E2M1 code = sign bit (bit 3) | magnitude index (bits 0-2) into
  ``E2M1_GRID = [0, 0.5, 1, 1.5, 2, 3, 4, 6]``.
* Two codes per byte, even element in the LOW nibble (Triton ``dot_scaled``
  convention: "first element in lower bits").
* Groups run along the last (K) dimension: MXFP4 = 32 values per E8M0 scale,
  NVFP4 = 16 values per E4M3 scale plus one FP32 tensor scale.
* Round-to-nearest is ties-to-even on the E2M1 code and saturates at 6, which
  is what ``cvt.rn.satfinite.e2m1x2.f32`` does in hardware.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import torch

E2M1_GRID = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
E2M1_MAX = 6.0
E4M3_MAX = 448.0

Fmt = Literal["mxfp4", "nvfp4"]
Rounding = Literal["rn", "sr"]
MxScaleMode = Literal["ocp", "ceil"]

GROUP_SIZE = {"mxfp4": 32, "nvfp4": 16}


@dataclass(frozen=True)
class Recipe:
    """The numerical contract of one quantizer.

    fmt:        mxfp4 (E8M0 scale / 32 values) or nvfp4 (E4M3 scale / 16 values + FP32 tensor scale)
    rounding:   rn (round-to-nearest-even) or sr (stochastic rounding)
    hadamard:   0 (off), 16 or 32: block Hadamard applied along K before quantization
    mx_scale:   MXFP4 only. "ocp" = OCP spec, 2^(floor(log2 amax) - 2), clips the block tail;
                "ceil" = smallest power of two that keeps amax <= 6 (no clipping).
    """

    fmt: Fmt = "mxfp4"
    rounding: Rounding = "rn"
    hadamard: int = 0
    mx_scale: MxScaleMode = "ocp"

    @property
    def group(self) -> int:
        return GROUP_SIZE[self.fmt]

    def tag(self) -> str:
        h = f"-h{self.hadamard}" if self.hadamard else ""
        s = f"-{self.mx_scale}" if self.fmt == "mxfp4" else ""
        return f"{self.fmt}-{self.rounding}{h}{s}"


# --------------------------------------------------------------------------- #
# E2M1 encode / decode
# --------------------------------------------------------------------------- #

def e2m1_encode_rn(v: torch.Tensor) -> torch.Tensor:
    """FP32 -> E2M1 code (uint8, 0..15), round-to-nearest-even, saturating.

    The midpoints between grid values are 0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.
    At a tie we pick the even code, hence the alternating > / >= pattern.
    The Triton kernel uses the exact same comparisons, so results are bitwise equal.
    """
    a = v.abs()
    code = (
        (a > 0.25).to(torch.uint8)
        + (a >= 0.75).to(torch.uint8)
        + (a > 1.25).to(torch.uint8)
        + (a >= 1.75).to(torch.uint8)
        + (a > 2.5).to(torch.uint8)
        + (a >= 3.5).to(torch.uint8)
        + (a > 5.0).to(torch.uint8)
    )
    sign = (v < 0).to(torch.uint8) << 3
    return code | sign


def e2m1_encode_sr(v: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
    """FP32 -> E2M1 code with stochastic rounding, given uniforms ``u`` in [0, 1).

    P(round up) = (|v| - lo) / (hi - lo). Values >= 6 saturate (so the full
    quantizer is not unbiased at the top of the range, only between grid points).
    """
    grid = E2M1_GRID.to(v.device)
    a = v.abs().clamp(max=E2M1_MAX)
    lo = (
        (a >= 0.5).to(torch.int64)
        + (a >= 1.0).to(torch.int64)
        + (a >= 1.5).to(torch.int64)
        + (a >= 2.0).to(torch.int64)
        + (a >= 3.0).to(torch.int64)
        + (a >= 4.0).to(torch.int64)
        + (a >= 6.0).to(torch.int64)
    )
    hi = (lo + 1).clamp(max=7)
    lo_v, hi_v = grid[lo], grid[hi]
    width = torch.where(hi_v > lo_v, hi_v - lo_v, torch.ones_like(hi_v))
    p_up = torch.where(hi_v > lo_v, (a - lo_v) / width, torch.zeros_like(a))
    code = (lo + (u < p_up).to(torch.int64)).to(torch.uint8)
    sign = (v < 0).to(torch.uint8) << 3
    return code | sign


def e2m1_decode(code: torch.Tensor) -> torch.Tensor:
    grid = E2M1_GRID.to(code.device)
    mag = grid[(code & 0x7).long()]
    return torch.where((code & 0x8) != 0, -mag, mag)


def pack_nibbles(code: torch.Tensor) -> torch.Tensor:
    """[..., K] uint8 codes -> [..., K/2] bytes, even element in the low nibble."""
    assert code.shape[-1] % 2 == 0
    lo = code[..., 0::2]
    hi = code[..., 1::2]
    return (lo | (hi << 4)).to(torch.uint8)


def unpack_nibbles(packed: torch.Tensor) -> torch.Tensor:
    lo = packed & 0x0F
    hi = packed >> 4
    return torch.stack([lo, hi], dim=-1).flatten(-2)


# --------------------------------------------------------------------------- #
# Hadamard
# --------------------------------------------------------------------------- #

def hadamard_matrix(n: int, device=None) -> torch.Tensor:
    """Unnormalised Sylvester Hadamard matrix of size n (entries +-1)."""
    assert n > 0 and (n & (n - 1)) == 0, "n must be a power of two"
    h = torch.ones(1, 1)
    while h.shape[0] < n:
        h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)], 0)
    return h.to(device)


def hadamard_signs(n: int, seed: int = 0) -> torch.Tensor:
    """Fixed random +-1 diagonal. Pass the same seed to kernel and reference."""
    g = torch.Generator().manual_seed(seed)
    return torch.randint(0, 2, (n,), generator=g).float() * 2 - 1


def rotation_matrix(n: int, seed: int = 0, device=None) -> torch.Tensor:
    """Matrix R (entries +-1, unnormalised) such that rotate(x) = x @ R / sqrt(n).

    R = diag(d) @ H^T, i.e. flip signs with d, then mix with H. Entries are
    exactly +-1 so the kernel can apply it as a BF16 tensor-core dot without
    rounding the matrix itself.
    """
    d = hadamard_signs(n, seed)
    return (d[:, None] * hadamard_matrix(n).T).to(device)


def apply_hadamard(x: torch.Tensor, n: int, seed: int = 0) -> torch.Tensor:
    """Block Hadamard along the last dimension, in FP32. Orthogonal: preserves dot products."""
    *lead, k = x.shape
    assert k % n == 0
    r = rotation_matrix(n, seed, x.device)
    xb = x.float().reshape(*lead, k // n, n)
    return (xb @ r).reshape(*lead, k) * (1.0 / math.sqrt(n))


# --------------------------------------------------------------------------- #
# Scales
# --------------------------------------------------------------------------- #

def _floor_log2(a: torch.Tensor) -> torch.Tensor:
    """Exact floor(log2(a)) for positive normal FP32 values, via the exponent bits."""
    bits = a.float().contiguous().view(torch.int32)
    return ((bits >> 23) & 0xFF) - 127


def mx_scale_exponent(amax: torch.Tensor, mode: MxScaleMode) -> torch.Tensor:
    """Unbiased E8M0 exponent e for each block; the block is encoded as x / 2^e.

    ocp:  e = floor(log2 amax) - 2           (amax / 2^e in [4, 8): values above 6 clip)
    ceil: e = smallest int with amax / 2^e <= 6
          = floor(log2 amax) - 2 if mantissa(amax) <= 1.5 else floor(log2 amax) - 1
    Exponents are clamped to [-126, 126] so 2^-e is always a normal FP32 number.
    Blocks with amax == 0 get e = -126.
    """
    f = _floor_log2(amax)
    e = f - 2
    if mode == "ceil":
        mant = amax.float().contiguous().view(torch.int32) & 0x7FFFFF
        e = torch.where(mant > 0x400000, e + 1, e)
    e = torch.where(amax > 0, e, torch.full_like(e, -126))
    return e.clamp(-126, 126)


def pow2(e: torch.Tensor) -> torch.Tensor:
    """2^e for integer e in [-126, 127], built from bits (exact)."""
    return ((e + 127).to(torch.int32) << 23).view(torch.float32)


def div_rn(a: torch.Tensor, b: float) -> torch.Tensor:
    """a / b with IEEE round-to-nearest, on any device.

    On CUDA, PyTorch computes ``tensor / python_scalar`` (and ``scalar / tensor``) as a
    multiplication by the reciprocal, which is not correctly rounded. Near an E4M3
    rounding tie that flips an NVFP4 scale (seen on the 5060 Ti: 27.625 / 6 * 2688/91
    gives 136.00002 instead of 136.0, so 144 instead of 128). Dividing by a tensor
    uses true division (div.rn), matching the kernels and the CPU.
    """
    return torch.div(a, torch.full_like(a, b))


def nv_global_encode_scale(x: torch.Tensor) -> torch.Tensor:
    """FP32 tensor-wide encode scale g = (448 * 6) / amax(x). Returned as a 1-element tensor."""
    amax = x.abs().max().float()
    num = torch.full_like(amax, E4M3_MAX * E2M1_MAX)
    g = torch.where(amax > 0, torch.div(num, torch.where(amax > 0, amax, torch.ones_like(amax))),
                    torch.ones_like(amax))
    return g.reshape(1)


# --------------------------------------------------------------------------- #
# Quantize / dequantize
# --------------------------------------------------------------------------- #

# --------------------------------------------------------------------------- #
# Scale layouts (decision D41)
# --------------------------------------------------------------------------- #
# "row": [rows, K/G], row-major.
# "swz": the layout of cuBLASLt, CUTLASS (sm_100 and sm_120) and QuTLASS. Atoms of 128 rows x 4
#        scale columns, 512 contiguous bytes each; element (r, c) of an atom sits at
#        (r % 32) * 16 + (r // 32) * 4 + c; atoms are stored row-block-major. Rows are padded to a
#        multiple of 128 and scale columns to a multiple of 4; the buffer is flat [n_bytes].
# Swizzling is an index permutation, so values are bit-identical in both layouts: correctness
# checks compare after unswizzling.
SCALE_LAYOUTS = ("row", "swz")
SWZ_ROWS, SWZ_COLS = 128, 4


def swz_padded(rows: int, cols: int) -> tuple[int, int]:
    return -(-rows // SWZ_ROWS) * SWZ_ROWS, -(-cols // SWZ_COLS) * SWZ_COLS


def swz_numel(rows: int, cols: int) -> int:
    rp, cp = swz_padded(rows, cols)
    return rp * cp


def swizzle_scales(s: torch.Tensor) -> torch.Tensor:
    """[rows, cols] scales -> flat swizzled buffer, same dtype; padding is zero."""
    rows, cols = s.shape
    rp, cp = swz_padded(rows, cols)
    u = s.view(torch.uint8)
    p = torch.zeros((rp, cp), dtype=torch.uint8, device=s.device)
    p[:rows, :cols] = u
    # r = rb*128 + i*32 + j, c = cb*4 + cc  ->  ((rb*CB + cb)*32 + j)*16 + i*4 + cc
    p = p.view(rp // 128, 4, 32, cp // 4, 4).permute(0, 3, 2, 1, 4).contiguous().view(-1)
    return p.view(s.dtype)


def unswizzle_scales(flat: torch.Tensor, rows: int, cols: int) -> torch.Tensor:
    """Inverse of swizzle_scales: the [rows, cols] row-major scales (padding dropped)."""
    rp, cp = swz_padded(rows, cols)
    u = flat.view(torch.uint8)
    assert u.numel() == rp * cp, f"swizzled buffer has {u.numel()} bytes, expected {rp * cp}"
    p = u.view(rp // 128, cp // 4, 32, 4, 4).permute(0, 3, 2, 1, 4).reshape(rp, cp)
    return p[:rows, :cols].contiguous().view(flat.dtype)


@dataclass
class QTensor:
    """A quantized [M, K] tensor.

    packed:  [M, K/2] uint8, two E2M1 codes per byte
    scales:  layout "row": [M, K/G] uint8 (E8M0 biased exponent) for mxfp4,
             [M, K/G] float8_e4m3fn for nvfp4;
             layout "swz": the same values swizzled into a flat buffer (see SCALE_LAYOUTS)
    global_scale: [1] FP32 encode scale (nvfp4 only); dequant multiplies by 1/global_scale
    """

    packed: torch.Tensor
    scales: torch.Tensor
    recipe: Recipe
    global_scale: torch.Tensor | None = None
    layout: str = "row"

    @property
    def shape(self):
        return (self.packed.shape[0], self.packed.shape[1] * 2)

    def rowmajor_scales(self) -> torch.Tensor:
        """The scales as [M, K/G], whatever the layout."""
        if self.layout == "row":
            return self.scales
        m, k = self.shape
        return unswizzle_scales(self.scales, m, k // self.recipe.group)


def to_layout(q: QTensor, layout: str) -> QTensor:
    """The same quantized tensor with its scales in `layout` (a copy of the scales)."""
    if layout not in SCALE_LAYOUTS:
        raise ValueError(f"layout must be one of {SCALE_LAYOUTS}, got {layout!r}")
    if layout == q.layout:
        return q
    s = q.rowmajor_scales()
    return QTensor(q.packed, swizzle_scales(s) if layout == "swz" else s, q.recipe, q.global_scale, layout)


def quantize(
    x: torch.Tensor,
    recipe: Recipe,
    *,
    uniforms: torch.Tensor | None = None,
    global_scale: torch.Tensor | None = None,
    hadamard_seed: int = 0,
) -> QTensor:
    """Quantize a 2D tensor along its last dimension.

    For nvfp4, ``global_scale`` may be passed in (the kernel receives it as an
    input, mirroring a separate amax pass); otherwise it is computed here.
    For SR, ``uniforms`` must have x's shape; if omitted they are drawn with torch.rand.
    """
    assert x.dim() == 2
    m, k = x.shape
    g = recipe.group
    assert k % g == 0, f"K={k} must be a multiple of the group size {g}"

    xf = x.float()
    if recipe.hadamard:
        assert k % recipe.hadamard == 0
        xf = apply_hadamard(xf, recipe.hadamard, hadamard_seed)

    blocks = xf.reshape(m, k // g, g)
    amax = blocks.abs().amax(-1)

    if recipe.fmt == "mxfp4":
        e = mx_scale_exponent(amax, recipe.mx_scale)
        scaled = blocks * pow2(-e)[..., None]
        scales = (e + 127).to(torch.uint8)
        gs = None
    else:
        gs = nv_global_encode_scale(x if not recipe.hadamard else xf) if global_scale is None else global_scale
        gs = gs.float().to(x.device)
        # decode scale in E4M3 units: s = amax/6 * g, rounded to E4M3 (RN, saturating)
        s = (div_rn(amax, E2M1_MAX) * gs).clamp(max=E4M3_MAX)
        s_fp8 = s.to(torch.float8_e4m3fn)
        s_f = s_fp8.float()
        enc = torch.where(s_f > 0, gs / s_f, torch.zeros_like(s_f))
        scaled = blocks * enc[..., None]
        scales = s_fp8
    scaled = scaled.reshape(m, k)

    if recipe.rounding == "rn":
        codes = e2m1_encode_rn(scaled)
    else:
        if uniforms is None:
            uniforms = torch.rand_like(scaled)
        codes = e2m1_encode_sr(scaled, uniforms)

    return QTensor(pack_nibbles(codes), scales, recipe, gs)


def dequantize(q: QTensor) -> torch.Tensor:
    """Back to FP32 [M, K]. Note: values stay in the Hadamard-rotated basis if one was applied."""
    m, k = q.shape
    g = q.recipe.group
    vals = e2m1_decode(unpack_nibbles(q.packed)).reshape(m, k // g, g)
    scales = q.rowmajor_scales()
    if q.recipe.fmt == "mxfp4":
        mult = pow2(scales.to(torch.int32) - 127)
    else:
        mult = scales.float() / q.global_scale.float()
    return (vals * mult[..., None]).reshape(m, k)


def gemm_reference(a: QTensor, b: QTensor) -> torch.Tensor:
    """C = A @ B^T in FP64 from dequantized operands. A: [M, K], B: [N, K]."""
    return dequantize(a).double() @ dequantize(b).double().T
