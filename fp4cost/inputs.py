"""Seeded test inputs: reproducible random tensors plus adversarial ones for correctness checks.

Every input is identified by (shape, recipe, index). The same triple always produces the
same tensor, so any failure can be reproduced exactly. Index 0 is the timing input (Gaussian
with a few outlier rows, like real activations); the others are only used to check
correctness, because a kernel's speed barely depends on the values it processes.

Kinds (CHECK_KINDS lists the order used by the sweep):
  randn       Gaussian bf16, a few rows x20 (index 0 and the other random slots)
  ties        values on FP4 grid points and midpoints (round-to-nearest-even ties), with block
              maxima on powers of two times 6 so MXFP4 scales are exact
  bf16_bits   random bf16 bit patterns over a wide exponent range: hits E4M3 scale ties,
              exponent edges and every mantissa pattern
  special     all-zero blocks, constant blocks, one huge value among tiny ones, -0.0,
              values at and just below FP4 saturation
  wide        Gaussian rows with log-uniform magnitudes from 1e-4 to 1e4
"""

from __future__ import annotations

import hashlib

import torch

CHECK_KINDS = ["randn", "ties", "randn", "bf16_bits", "randn", "special", "randn", "wide", "randn", "randn"]
FP4_POINTS = torch.tensor([0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0])


def input_seed(shape: dict, tag: str, index: int) -> int:
    """A stable 63-bit seed for (shape, recipe/role tag, index). Not Python's hash(), which is salted."""
    key = "x".join(str(int(shape[k])) for k in ("M", "N", "K") if k in shape) + f"|{tag}|{index}"
    return int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], "little") >> 1


def input_kind(index: int) -> str:
    return CHECK_KINDS[index % len(CHECK_KINDS)]


def make_input(m: int, k: int, seed: int, kind: str = "randn", device="cuda", group: int = 32) -> torch.Tensor:
    """A [m, k] bf16 tensor. Generated on the CPU from `seed`, so it is identical on every device."""
    g = torch.Generator().manual_seed(seed)
    if kind == "randn":
        x = torch.randn(m, k, generator=g)
        x[: max(1, m // 64)] *= 20
    elif kind == "wide":
        mag = torch.exp(torch.empty(m, 1).uniform_(-9.2, 9.2, generator=g))  # 1e-4 .. 1e4
        x = torch.randn(m, k, generator=g) * mag
    elif kind == "ties":
        pts = FP4_POINTS[torch.randint(0, len(FP4_POINTS), (m, k), generator=g)]
        sign = torch.where(torch.rand(m, k, generator=g) < 0.5, -1.0, 1.0)
        blocks = (pts * sign).reshape(m, k // group, group)
        blocks[..., 0] = 6.0 * torch.where(torch.rand(m, k // group, generator=g) < 0.5, -1.0, 1.0)
        exp = torch.randint(-8, 9, (m, k // group, 1), generator=g).float()
        x = (blocks * torch.exp2(exp)).reshape(m, k)
    elif kind == "bf16_bits":
        exp = torch.randint(127 - 40, 127 + 40, (m, k), generator=g)  # 2^-40 .. 2^40: no overflow downstream
        mant = torch.randint(0, 128, (m, k), generator=g)
        sign = torch.randint(0, 2, (m, k), generator=g)
        bits = (sign << 15) | (exp << 7) | mant
        x = bits.to(torch.int16).view(torch.bfloat16).float()
    elif kind == "special":
        x = torch.randn(m, k, generator=g)
        blocks = x.reshape(m, k // group, group)
        pick = torch.randint(0, 6, (m, k // group), generator=g)
        blocks[pick == 0] = 0.0                                               # all-zero block
        blocks[pick == 1] = blocks[pick == 1][:, :1].expand(-1, group)        # constant block
        tiny = blocks[pick == 2] * 1e-6                                       # one huge value, rest tiny
        tiny[:, 0] = 1e4
        blocks[pick == 2] = tiny
        blocks[pick == 3] = -0.0                                              # negative zero
        sat = torch.full_like(blocks[pick == 4], 6.0)                         # at and just below saturation
        sat[:, 1::2] = 5.999
        blocks[pick == 4] = sat
        x = blocks.reshape(m, k)
    else:
        raise ValueError(f"unknown input kind {kind!r}")
    return x.to(torch.bfloat16).to(device)
