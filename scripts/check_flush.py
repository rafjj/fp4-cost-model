"""Launch kernels after each L2 flush mode, for Nsight Compute counters (decision D33).

Not a timing script. For each (kernel, flush mode) it runs: launch (dirties L2 with this
kernel's output), flush, launch. The second launch of each pair is the one to read. Run it
under ncu with application replay, so every counter pass sees the same L2 state, and with
ncu's own cache flush and clock locking off:

    ncu --replay-mode application --cache-control none --clock-control none \
        --kernel-name regex:'_block_scaled_gemm_kernel|_quantize_kernel' --csv \
        --metrics gpu__time_duration.sum,lts__t_sector_hit_rate.pct,dram__bytes_op_read.sum,dram__bytes_op_write.sum,lts__t_sector_op_read_hit_rate.pct \
        python scripts/check_flush.py

What "clean" must show on the second launch: L2 hit rate near the warm-L2 floor of a
streaming kernel, DRAM writes about equal to the kernel's own output (no foreign write-back),
and DRAM reads about equal to its own inputs.
"""

import sys

import torch

from fp4cost.harness.timing import FLUSH_MODES, L2Flusher
from fp4cost.kernels.gemm import GemmConfig, gemm_triton
from fp4cost.kernels.quantize import QuantConfig, quantize_triton
from fp4cost.reference import Recipe, quantize

L2_BYTES = torch.cuda.get_device_properties(0).L2_cache_size


def cases():
    rec = Recipe("mxfp4", "rn", 0, "ocp")
    # GEMM: Llama-3-8B gate_up, weights (~62 MB) exceed the 32 MB L2
    n, k = 28672, 4096
    b = quantize(torch.randn(n, k, device="cuda"), rec)
    for m in (128, 2048):
        a = quantize(torch.randn(m, k, device="cuda"), rec)
        out = torch.empty(m, n, dtype=torch.bfloat16, device="cuda")
        for ev in ("none", "a_last_b_first"):
            cfg = GemmConfig(128, 128, 128, 8, 8, 3, ev)
            yield (f"gemm M={m} N={n} K={k} {cfg.key()} out={out.numel() * 2 / 2**20:.0f}MiB",
                   lambda a=a, out=out, cfg=cfg: gemm_triton(a, b, cfg, out=out))
    # quantizer: M = 1024, the shape with the largest dirty-flush penalty (1.41x)
    x = torch.randn(1024, 4096, device="cuda", dtype=torch.bfloat16)
    for qc in (QuantConfig(16, 128, 4), QuantConfig(64, 256, 8)):
        yield (f"quant M=1024 K=4096 {qc.key()}", lambda qc=qc: quantize_triton(x, rec, qc))


def main():
    flushers = {mode: L2Flusher(L2_BYTES, mode=mode) for mode in FLUSH_MODES}
    for label, fn in cases():
        fn()  # compile outside the counted pairs
        torch.cuda.synchronize()
        for mode in ("warm",) + FLUSH_MODES:
            fn()
            if mode != "warm":
                flushers[mode]()
            fn()
            torch.cuda.synchronize()
            print(f"pair: {label} flush={mode}", file=sys.stderr)


if __name__ == "__main__":
    main()
