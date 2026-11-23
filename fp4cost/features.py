"""Structure-aware features for the cost models (RQ2).

These are the "physics" inputs: grid size G, occupancy, waves, tail-wave
utilisation, bytes moved and FLOPs. GBDT gets them as extra columns (the
ablation); the WaveTune-style model is built directly on G, L and waves.

Occupancy here is an analytic estimate from the compiled kernel's register
and shared-memory usage. Validate it against Nsight Compute's "achieved
occupancy" on a handful of configs in week 3-4 before relying on it.
"""

from __future__ import annotations

import math

# Max resident CTAs per SM by compute capability. sm_120 value from the CUDA
# programming guide's compute-capability table; verify with deviceQuery.
MAX_CTAS_PER_SM = {"sm_120": 32, "sm_121": 32, "sm_100": 32, "sm_90": 32, "sm_89": 24}


def ctas_per_sm(num_warps: int, n_regs: int, shared_bytes: int, dev: dict) -> int:
    threads = 32 * num_warps
    limits = [MAX_CTAS_PER_SM.get(dev["capability"], 16), dev["max_threads_per_sm"] // threads]
    if n_regs > 0:
        regs_per_cta = math.ceil(n_regs * threads / 256) * 256  # allocation granularity
        limits.append(dev["regs_per_sm"] // regs_per_cta)
    if shared_bytes > 0 and dev.get("smem_per_sm", 0) > 0:
        limits.append(dev["smem_per_sm"] // (shared_bytes + 1024))  # ~1 KB reserved per CTA
    return max(0, min(limits))


def wave_features(grid: int, occ: int, sm_count: int) -> dict:
    """G, concurrent slots, number of waves and how full the last wave is."""
    slots = max(1, occ * sm_count)
    waves = math.ceil(grid / slots) if grid else 0
    tail = grid - (waves - 1) * slots if waves else 0
    return {
        "G": grid,
        "occ_ctas_per_sm": occ,
        "slots": slots,
        "waves": waves,
        "tail_ctas": tail,
        "tail_util": tail / slots if slots else 0.0,
        "wave_eff": grid / (waves * slots) if waves else 0.0,
    }


def roofline_us(bytes_moved: int, flops: int, dram_gbps: float, peak_tflops: float) -> float:
    """Lower bound on runtime in microseconds: max(memory time, compute time)."""
    t_mem = bytes_moved / (dram_gbps * 1e3)
    t_cmp = flops / (peak_tflops * 1e6) if flops else 0.0
    return max(t_mem, t_cmp)


def l2_regime(working_set_bytes: int, l2_bytes: int) -> str:
    """Label a shape by whether its compulsory working set fits in L2."""
    if working_set_bytes <= 0.5 * l2_bytes:
        return "in_l2"
    if working_set_bytes >= 2 * l2_bytes:
        return "dram"
    return "mixed"
