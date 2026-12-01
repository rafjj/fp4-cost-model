"""Shape sets for the spread test and the dataset.

Two sources:
  1. Llama-3-8B layer shapes (the realistic workload).
  2. Wave-boundary shapes: sizes whose program count lands just below, on and
     just above a multiple of the SM count, for a reference tile size. These
     are where wave quantization is most visible, so the cost model must see them.

All shapes are sized to fit an 8 GB card with room to spare.
"""

from __future__ import annotations

import random

# (name, N, K) for the four linear projections of one Llama-3-8B block
LLAMA8B_LINEARS = [
    ("qkv", 6144, 4096),
    ("o_proj", 4096, 4096),
    ("gate_up", 28672, 4096),
    ("down", 4096, 14336),
]
# Token counts (M) of the Llama set, which decides the gate (D3, D35). Decode sizes (D37): M = 1 is
# single-sequence decode; 16, 32, 64 are where a BLOCK_M of the config space fits exactly (the
# sm_120 block-scaled mma is m16n8k64, so every M from 1 to 16 runs the same 16-row tile, masked).
# Prefill and chunked-prefill sizes as before. Every shape gets one vote in the pooled gate:
# decode is 16 of 40 GEMM shapes and 8 of 20 quantizer shapes, a deliberate weighting (D37).
DECODE_TOKEN_COUNTS = [1, 16, 32, 64]
PREFILL_TOKEN_COUNTS = [128, 512, 1024, 2048, 4096, 8192]
TOKEN_COUNTS = DECODE_TOKEN_COUNTS + PREFILL_TOKEN_COUNTS


def gemm_shapes(sm_count: int = 36, seed: int = 0, n_wave: int = 12) -> list[dict]:
    """(M, N, K) shapes for family C."""
    shapes = [
        {"M": m, "N": n, "K": k, "source": f"llama8b_{name}"}
        for name, n, k in LLAMA8B_LINEARS
        for m in TOKEN_COUNTS
    ]
    # wave-boundary shapes for a 128x128 reference tile: tiles = c * SMs + {-1, 0, +1}
    rng = random.Random(seed)
    for _ in range(n_wave):
        waves = rng.choice([1, 2, 3, 4, 6, 8])
        target_tiles = waves * sm_count + rng.choice([-1, 0, 1])
        tiles_n = rng.choice([8, 12, 16, 24, 32])
        tiles_m = max(1, round(target_tiles / tiles_n))
        shapes.append({"M": tiles_m * 128, "N": tiles_n * 128, "K": rng.choice([2048, 4096, 8192]),
                       "source": "wave_boundary"})
    return _dedupe(shapes)


def quant_shapes(sm_count: int = 36) -> list[dict]:
    """(M, K) shapes for families A/B: activations entering each Llama linear, plus wave probes."""
    shapes = [
        {"M": m, "K": k, "source": f"llama8b_{name}_input"}
        for name, _, k in LLAMA8B_LINEARS
        for m in TOKEN_COUNTS
    ]
    # Small-M probes: few rows means few programs, so waves and tail effects dominate. M = 16, 32
    # and 64 at K = 4096 are Llama decode shapes since D37 (listed first, so _dedupe keeps them
    # in the Llama set); the SM-count multiples stay probes.
    for m in [16, 32, 64, sm_count, sm_count * 2, sm_count * 4 + 1]:
        shapes.append({"M": m, "K": 4096, "source": "wave_probe"})
    # Large shapes well beyond L2 (DRAM-bound regime)
    for m in [16384, 32768]:
        shapes.append({"M": m, "K": 4096, "source": "dram_probe"})
    return _dedupe(shapes)


def quick_shapes(shapes: list[dict]) -> list[dict]:
    """Three Llama shapes for --quick runs: the smallest, the median and the largest by M*N*K (or
    M*K), so a quick run covers decode, prefill and the longest timing block (D37). The first
    three shapes of the list used to be taken, which after D37 would all be decode qkv."""
    llama = sorted((s for s in shapes if str(s["source"]).startswith("llama")),
                   key=lambda s: (s["M"] * s.get("N", 1) * s["K"], s["M"]))
    if len(llama) < 3:
        return llama
    return [llama[0], llama[len(llama) // 2], llama[-1]]


def _dedupe(shapes):
    seen, out = set(), []
    for s in shapes:
        key = tuple(v for k, v in sorted(s.items()) if k != "source")
        if key not in seen:
            seen.add(key)
            out.append(s)
    return out
