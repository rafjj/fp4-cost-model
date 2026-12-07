"""Kernel family C: block-scaled FP4 GEMM, C[M, N] = A[M, K] @ B[N, K]^T (the "TN" layout).

Built on ``tl.dot_scaled``. On sm_120 this must lower to the warp-level
``mma.sync ... block_scale`` instructions; if Triton cannot, it silently
*emulates* by upcasting to BF16 (see the dot_scaled docstring). Always run
``scripts/check_native_path.py`` before trusting any timing from this kernel.

Knobs exposed (``GemmConfig``):
  BLOCK_M, BLOCK_N  output tile
  BLOCK_K           logical K elements per main-loop iteration
  GROUP_M           tile swizzle for L2 reuse (1 = row-major tile order)
  num_warps, num_stages
  EVICT             L2 eviction priority for the operand loads (decision D29): "none", or
                    "a_last_b_first" (keep activations A, stream weights B). Measured on gate_up:
                    no DRAM saving at M = 128, 11% more DRAM reads at M = 2048, so it is a knob
  LAYOUT            scale layout read (decision D41): "row" ([rows, K/G]), "swz" (swizzled 128x4
                    atoms, see reference.SCALE_LAYOUTS; addresses computed per element, any tile),
                    or "swz_atom" (the same layout, whole 512 B atoms loaded and un-swizzled in
                    registers; only for BLOCK_M and BLOCK_N multiples of 128 with whole atoms
                    along K). Feasibility: scripts/check_swizzle.py (native path, bit-exact).

Inputs follow ``fp4cost.reference.QTensor``: packed [rows, K/2] uint8 codes and
[rows, K/G] scales (uint8 E8M0 for mxfp4, float8_e4m3fn for nvfp4). For nvfp4
the two FP32 tensor scales are folded into one ``alpha`` applied in the epilogue.

Out of scope after the gate (no family passed; see README.md and
docs/decision-log.md): split-K, persistent scheduling, a CUTLASS sm_120 backend
for comparison, and fusing the quantizer into the A-operand prologue. They were
in the original plan and were not started.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import asdict, dataclass

import torch
import triton
import triton.language as tl

from ..reference import QTensor, swz_padded


@dataclass(frozen=True)
class GemmConfig:
    BLOCK_M: int
    BLOCK_N: int
    BLOCK_K: int
    GROUP_M: int
    num_warps: int
    num_stages: int
    EVICT: str = "none"
    LAYOUT: str = "row"

    def as_dict(self):
        return asdict(self)

    def key(self) -> str:
        # EVICT="none" and LAYOUT="row" keep the key it had before those knobs existed
        ev = "" if self.EVICT == "none" else f"_e{EVICT_SHORT[self.EVICT]}"
        lay = "" if self.LAYOUT == "row" else f"_{self.LAYOUT}"
        return (f"m{self.BLOCK_M}_n{self.BLOCK_N}_k{self.BLOCK_K}_g{self.GROUP_M}"
                f"_w{self.num_warps}_s{self.num_stages}{ev}{lay}")

    @property
    def scale_layout(self) -> str:
        """The layout the inputs' scales must be in: "row" or "swz"."""
        return "row" if self.LAYOUT == "row" else "swz"

    def smem_bytes(self, group: int) -> int:
        """Rough shared-memory estimate per CTA: pipelined A/B tiles + their scales."""
        per_stage = (self.BLOCK_M + self.BLOCK_N) * (self.BLOCK_K // 2 + self.BLOCK_K // group)
        return per_stage * self.num_stages


# EVICT value -> (eviction_policy for A and its scales, for B and its scales). Triton turns these
# into createpolicy.fractional.L2::evict_* hints, also on the pipelined cp.async path.
EVICT_POLICIES = {"none": ("", ""), "a_last_b_first": ("evict_last", "evict_first")}
EVICT_SHORT = {"a_last_b_first": "alb"}
GEMM_LAYOUTS = ("row", "swz", "swz_atom")
_SW = {"row": 0, "swz": 1, "swz_atom": 2}


def atom_load_ok(bm: int, bn: int, bk: int, group: int) -> bool:
    """swz_atom loads whole 128-row atoms for both operands and whole atoms (4 scales) along K."""
    return bm % 128 == 0 and bn % 128 == 0 and (bk // group) % 4 == 0


# sm_120 opt-in shared memory per block is ~99 KB (vs ~227 KB on sm_100).
# Configs above this are pruned up front; the harness still records any that fail to compile.
SM120_SMEM_LIMIT = 99 * 1024


def gemm_config_space(group: int = 32, smem_limit: int = SM120_SMEM_LIMIT) -> list[GemmConfig]:
    out = []
    for bm, bn, bk, gm, w, st, ev in itertools.product(
        [16, 32, 64, 128], [32, 64, 128, 256], [64, 128, 256], [1, 8], [4, 8], [2, 3, 4], list(EVICT_POLICIES)
    ):
        c = GemmConfig(bm, bn, bk, gm, w, st, ev)
        if c.smem_bytes(group) > smem_limit:
            continue
        if bm * bn > 128 * 128 and w < 8:  # big tiles need more warps to hold the accumulator
            continue
        # D41: every config in both scale layouts, plus the atom load where it applies
        for lay in GEMM_LAYOUTS:
            if lay == "swz_atom" and not atom_load_ok(bm, bn, bk, group):
                continue
            out.append(GemmConfig(bm, bn, bk, gm, w, st, ev, lay))
    return out


DEFAULT_GEMM_CONFIG = GemmConfig(BLOCK_M=128, BLOCK_N=128, BLOCK_K=128, GROUP_M=8, num_warps=8, num_stages=3)


@triton.jit
def _load_scales(s_ptr, row0, rows, ki, stride_s, CB, n_rows,
                 GROUP: tl.constexpr, BLOCK_R: tl.constexpr, BLOCK_K: tl.constexpr,
                 SW: tl.constexpr, EV: tl.constexpr):
    """The [BLOCK_R, BLOCK_K / GROUP] scales of rows `rows` (starting at row0) for K step ki."""
    NS: tl.constexpr = BLOCK_K // GROUP
    if SW == 0:
        cols = ki * NS + tl.arange(0, NS)
        return tl.load(s_ptr + rows[:, None] * stride_s + cols[None, :],
                       mask=rows[:, None] < n_rows, other=0, eviction_policy=EV)
    elif SW == 1:
        # swizzled, per-element addresses; rows are padded to 128, so every address is in bounds
        cols = ki * NS + tl.arange(0, NS)
        r = rows[:, None]
        c = cols[None, :]
        off = ((r // 128) * CB + c // 4) * 512 + (r % 32) * 16 + ((r // 32) % 4) * 4 + c % 4
        return tl.load(s_ptr + off, eviction_policy=EV)
    else:
        # swizzled, whole atoms: [RB, CBT, 512] loaded flat, then un-swizzled in registers
        RB: tl.constexpr = BLOCK_R // 128
        CBT: tl.constexpr = NS // 4
        a_rb = tl.arange(0, RB)
        a_cb = tl.arange(0, CBT)
        a_in = tl.arange(0, 512)
        base = (((row0 // 128) + a_rb[:, None, None]) * CB + ki * CBT + a_cb[None, :, None]) * 512 \
            + a_in[None, None, :]
        flat = tl.load(s_ptr + base, eviction_policy=EV)
        x = tl.reshape(flat, (RB, CBT, 32, 4, 4))                 # [rb, cb, j, i, c]
        x = tl.permute(x, (0, 3, 2, 1, 4))                         # [rb, i, j, cb, c]
        return tl.reshape(x, (BLOCK_R, NS))


@triton.jit
def _block_scaled_gemm_kernel(
    a_ptr, b_ptr, sa_ptr, sb_ptr, c_ptr, alpha_ptr,
    M, N, K,
    stride_am, stride_bn, stride_sam, stride_sbn, stride_cm, CBA, CBB,
    GROUP: tl.constexpr,
    HAS_ALPHA: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
    EV_A: tl.constexpr,
    EV_B: tl.constexpr,
    SW: tl.constexpr,
):
    # ---- tile swizzle: GROUP_M rows of tiles are walked column by column for L2 reuse
    pid = tl.program_id(0)
    num_m = tl.cdiv(M, BLOCK_M)
    num_n = tl.cdiv(N, BLOCK_N)
    tiles_per_group = GROUP_M * num_n
    group_id = pid // tiles_per_group
    first_m = group_id * GROUP_M
    group_rows = min(num_m - first_m, GROUP_M)
    pid_m = first_m + (pid % tiles_per_group) % group_rows
    pid_n = (pid % tiles_per_group) // group_rows

    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    rkp = tl.arange(0, BLOCK_K // 2)        # packed bytes along K

    a_ptrs = a_ptr + rm[:, None] * stride_am + rkp[None, :]
    b_ptrs = b_ptr + rn[:, None] * stride_bn + rkp[None, :]
    m_mask = rm[:, None] < M
    n_mask = rn[:, None] < N

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for ki in range(0, tl.cdiv(K, BLOCK_K)):
        a = tl.load(a_ptrs, mask=m_mask, other=0, eviction_policy=EV_A)
        b = tl.load(b_ptrs, mask=n_mask, other=0, eviction_policy=EV_B)
        # Scales arrive as raw bytes (uint8) for both formats: Triton can't fill masked
        # lanes of an fp8 load with an integer 0, so NVFP4's E4M3 scales are bitcast here.
        sa = _load_scales(sa_ptr, pid_m * BLOCK_M, rm, ki, stride_sam, CBA, M, GROUP, BLOCK_M, BLOCK_K, SW, EV_A)
        sb = _load_scales(sb_ptr, pid_n * BLOCK_N, rn, ki, stride_sbn, CBB, N, GROUP, BLOCK_N, BLOCK_K, SW, EV_B)
        if HAS_ALPHA:
            sa = sa.to(tl.float8e4nv, bitcast=True)
            sb = sb.to(tl.float8e4nv, bitcast=True)
        acc = tl.dot_scaled(a, sa, "e2m1", tl.trans(b), sb, "e2m1", acc)
        a_ptrs += BLOCK_K // 2
        b_ptrs += BLOCK_K // 2

    if HAS_ALPHA:
        acc = acc * tl.load(alpha_ptr)
    c_ptrs = c_ptr + rm[:, None] * stride_cm + rn[None, :]
    tl.store(c_ptrs, acc.to(tl.bfloat16), mask=m_mask & (rn[None, :] < N))


def gemm_triton(a: QTensor, b: QTensor, config: GemmConfig = DEFAULT_GEMM_CONFIG, *, out=None, alpha=None):
    """C = A @ B^T in BF16. Returns (C, compiled_kernel).

    For NVFP4, pass ``alpha`` = 1 / (global_scale_a * global_scale_b) when timing: computing it
    here launches small kernels inside every call (the harness precomputes it once per input).
    """
    assert a.recipe.fmt == b.recipe.fmt, "mixed formats are out of scope"
    m, k = a.shape
    n, kb = b.shape
    assert k == kb and k % config.BLOCK_K == 0, f"K={k} must be a multiple of BLOCK_K={config.BLOCK_K}"
    g = a.recipe.group
    if out is None:
        out = torch.empty((m, n), dtype=torch.bfloat16, device=a.packed.device)
    # rows may be strided (padded or sliced views); columns must be contiguous: the kernel adds
    # column offsets without a stride
    lay = config.scale_layout
    assert a.layout == lay and b.layout == lay, \
        f"config {config.key()} reads {lay!r} scales; got a: {a.layout!r}, b: {b.layout!r} (reference.to_layout)"
    if config.LAYOUT == "swz_atom":
        assert atom_load_ok(config.BLOCK_M, config.BLOCK_N, config.BLOCK_K, g), f"{config.key()}: no whole atoms"
    for name, t in (("a.packed", a.packed), ("b.packed", b.packed), ("out", out)):
        assert t.dim() == 2 and t.stride(1) == 1, f"{name} must have contiguous columns (stride {t.stride()})"
    if lay == "row":
        for name, t in (("a.scales", a.scales), ("b.scales", b.scales)):
            assert t.dim() == 2 and t.stride(1) == 1, f"{name} must have contiguous columns (stride {t.stride()})"
        ssa, ssb, cba, cbb = a.scales.stride(0), b.scales.stride(0), 0, 0
    else:
        for name, t in (("a.scales", a.scales), ("b.scales", b.scales)):
            assert t.dim() == 1 and t.is_contiguous(), f"{name}: swizzled scales are a flat contiguous buffer"
        ssa = ssb = 0
        cba, cbb = swz_padded(m, k // g)[1] // 4, swz_padded(n, k // g)[1] // 4
    is_nv = a.recipe.fmt == "nvfp4"
    if is_nv and alpha is None:
        alpha = (1.0 / (a.global_scale.float() * b.global_scale.float())).reshape(1)
    alpha_arg = alpha if alpha is not None else out  # dummy pointer when unused

    grid = (triton.cdiv(m, config.BLOCK_M) * triton.cdiv(n, config.BLOCK_N),)
    compiled = _block_scaled_gemm_kernel[grid](
        a.packed, b.packed, a.scales.view(torch.uint8), b.scales.view(torch.uint8), out, alpha_arg,
        m, n, k,
        a.packed.stride(0), b.packed.stride(0), ssa, ssb, out.stride(0), cba, cbb,
        GROUP=g,
        HAS_ALPHA=int(is_nv),
        BLOCK_M=config.BLOCK_M,
        BLOCK_N=config.BLOCK_N,
        BLOCK_K=config.BLOCK_K,
        GROUP_M=config.GROUP_M,
        EV_A=EVICT_POLICIES[config.EVICT][0],
        EV_B=EVICT_POLICIES[config.EVICT][1],
        SW=_SW[config.LAYOUT],
        num_warps=config.num_warps,
        num_stages=config.num_stages,
    )
    return out, compiled


def gemm_bytes_moved(m: int, n: int, k: int, group: int) -> int:
    """Compulsory traffic: both packed operands + scales once, BF16 output once."""
    return (m + n) * (k // 2 + k // group) + m * n * 2


def gemm_flops(m: int, n: int, k: int) -> int:
    return 2 * m * n * k


def gemm_grid_size(m: int, n: int, config: GemmConfig) -> int:
    return math.ceil(m / config.BLOCK_M) * math.ceil(n / config.BLOCK_N)
