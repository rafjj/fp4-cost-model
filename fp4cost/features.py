"""Structure-aware features for the cost models (RQ2).

These are the "physics" inputs: grid size G, occupancy, waves, tail-wave
utilisation, bytes moved and FLOPs. GBDT gets them as extra columns (the
ablation); the WaveTune-style model is built directly on G, L and waves.

Occupancy here is the theoretical value from the compiled kernel's register
and shared-memory usage, following the CUDA occupancy calculator
(cuda_occupancy.h); tests/test_occupancy.py checks it against the driver.
"""

from __future__ import annotations

import math

# Max resident CTAs per SM by compute capability, from cudaOccMaxBlocksPerMultiprocessor in
# cuda_occupancy.h (CUDA 13). All of 12.x is 24; tests/test_occupancy.py checks it on the GPU.
MAX_CTAS_PER_SM = {"sm_120": 24, "sm_121": 24, "sm_100": 32, "sm_90": 32, "sm_89": 24}


REG_ALLOC_UNIT = 256          # registers, allocated per warp
SUB_PARTITIONS = 4            # SMSPs per SM; each owns regs_per_sm / 4 registers
MAX_REGS_PER_THREAD = 256
SMEM_RESERVED = 1024          # bytes per CTA (reservedSharedMemPerBlock)
SMEM_ALLOC_UNIT = 128


def regs_ctas_per_sm(num_warps: int, n_regs: int, dev: dict) -> int:
    """Register limit on resident CTAs, ported from cudaOccMaxBlocksPerSMRegsLimit (cuda_occupancy.h).

    Registers go to warps in 256-register units, and each SM sub-partition fills its own share,
    so the floor is taken per sub-partition. The per-block check rounds the warp count up to a
    multiple of 4, as the hardware does.
    """
    regs_per_warp = math.ceil(n_regs * 32 / REG_ALLOC_UNIT) * REG_ALLOC_UNIT
    regs_per_block = dev.get("regs_per_block", 65536)
    hw_check = regs_per_warp * math.ceil(num_warps / SUB_PARTITIONS) * SUB_PARTITIONS
    if n_regs > MAX_REGS_PER_THREAD or regs_per_warp * num_warps > regs_per_block or hw_check > regs_per_block:
        return 0
    warps_per_sp = (dev["regs_per_sm"] // SUB_PARTITIONS) // regs_per_warp
    return warps_per_sp * SUB_PARTITIONS // num_warps


def ctas_per_sm(num_warps: int, n_regs: int, shared_bytes: int, dev: dict) -> int:
    threads = 32 * num_warps
    limits = [MAX_CTAS_PER_SM.get(dev["capability"], 16), dev["max_threads_per_sm"] // threads]
    if n_regs > 0:
        limits.append(regs_ctas_per_sm(num_warps, n_regs, dev))
    if shared_bytes > 0 and dev.get("smem_per_sm", 0) > 0:
        # 1 KB reserved per CTA by the driver, then rounded to the 128-byte allocation unit
        smem_per_cta = math.ceil((shared_bytes + SMEM_RESERVED) / SMEM_ALLOC_UNIT) * SMEM_ALLOC_UNIT
        limits.append(dev["smem_per_sm"] // smem_per_cta)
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


# Spec-sheet peaks for the roofline features, keyed by the sweep's "gpu" column. FP4 is the dense
# tensor-core rate. On one GPU these only shift the log features by a constant, which trees ignore;
# they matter once data from several GPUs is pooled.
DEVICE_PEAKS = {
    "NVIDIA GeForce RTX 5060 Ti": {"dram_gbps": 448.0, "fp4_tflops": 380.0},
    "toy": {"dram_gbps": 448.0, "fp4_tflops": 380.0},
}
DEFAULT_PEAKS = DEVICE_PEAKS["NVIDIA GeForce RTX 5060 Ti"]


def device_peaks(gpu: str) -> dict:
    return DEVICE_PEAKS.get(gpu, DEFAULT_PEAKS)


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
