"""A toy wave-structured latency simulator that writes sweep-shaped DataFrames.

It is NOT a model of the 5060 Ti. Its only job is to let you build and debug
the analysis and cost-model code before real data exists, and to give the
tests something with known structure (waves, tails, per-config overheads) to
recover. Delete its numbers from your head once real data arrives.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from . import features
from .kernels.gemm import gemm_bytes_moved, gemm_config_space, gemm_flops, gemm_grid_size
from .shapes import gemm_shapes

TOY_DEVICE = {"capability": "sm_120", "sm_count": 36, "l2_bytes": 32 << 20, "max_threads_per_sm": 1536,
              "regs_per_sm": 65536, "smem_per_sm": 100 << 10, "dram_gbps": 448.0, "fp4_tflops": 380.0}


def synthetic_gemm_sweep(n_configs: int = 60, seed: int = 0, noise: float = 0.03) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dev = TOY_DEVICE
    space = gemm_config_space(32)
    configs = [space[i] for i in rng.choice(len(space), size=min(n_configs, len(space)), replace=False)]
    rows = []
    for shape in gemm_shapes(dev["sm_count"], seed=seed):
        m, n, k = shape["M"], shape["N"], shape["K"]
        for c in configs:
            g = gemm_grid_size(m, n, c)
            occ = max(1, min(4, (64 * 1024) // max(1, c.BLOCK_M * c.BLOCK_N * 2)))
            wf = features.wave_features(g, occ, dev["sm_count"])
            # per-CTA time: compute on the tile + reloading A/B tiles, worse for small tiles
            tile_flops = 2 * c.BLOCK_M * c.BLOCK_N * k
            tile_bytes = (c.BLOCK_M + c.BLOCK_N) * k * 0.53
            per_sm_tflops = dev["fp4_tflops"] / dev["sm_count"] * (0.35 + 0.65 * min(1, c.BLOCK_M * c.BLOCK_N / 16384))
            t_cta = max(tile_flops / (per_sm_tflops * 1e6 * occ), tile_bytes / (dev["dram_gbps"] / dev["sm_count"] * 1e3))
            t = 4.0 + wf["waves"] * t_cta * (1 + 0.08 * c.num_stages ** -1) + 0.5 * c.num_warps
            t *= math.exp(rng.normal(0, noise))
            b = gemm_bytes_moved(m, n, k, 32)
            rows.append({
                "family": "gemm", "recipe": "mxfp4-rn", "shape_M": m, "shape_N": n, "shape_K": k,
                "shape_source": shape["source"], "config": c.key(),
                **{f"cfg_{kk}": v for kk, v in c.as_dict().items()},
                "status": "ok", "median_us": t, "iqr_us": t * noise,
                # split-half medians (decision D4): each half carries its own noise around t
                "median_a_us": t * math.exp(rng.normal(0, noise)), "median_b_us": t * math.exp(rng.normal(0, noise)), "bytes": b, "flops": gemm_flops(m, n, k),
                "regime": features.l2_regime(b, dev["l2_bytes"]), "n_regs": 128, "shared_bytes": 0,
                "gpu": "toy", "sm_count": dev["sm_count"], **wf,
            })
    return pd.DataFrame(rows)
