"""Launch the GEMM with and without L2 eviction hints, for Nsight Compute counters (decision D29).

Not a timing script (no harness, one launch pair per variant): run it under ncu, e.g.

    ncu --kernel-name _block_scaled_gemm_kernel --csv \
        --metrics dram__bytes_op_read.sum,lts__t_sector_hit_rate.pct,lts__t_sectors_op_read_evict_first.sum,lts__t_sectors_op_read.sum \
        python scripts/probe_evict.py

The second launch of each pair is the one to read. Shape: Llama-3-8B gate_up (N = 28672, K = 4096),
whose weights (~62 MB) exceed the 32 MB L2.
"""

import argparse
import sys

import torch

from fp4cost.kernels.gemm import GemmConfig, gemm_triton
from fp4cost.reference import Recipe, quantize


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--m", type=int, nargs="+", default=[128, 2048])
    p.add_argument("--n", type=int, default=28672)
    p.add_argument("--k", type=int, default=4096)
    args = p.parse_args()
    rec = Recipe("mxfp4", "rn", 0, "ocp")
    b = quantize(torch.randn(args.n, args.k, device="cuda"), rec)
    for m in args.m:
        a = quantize(torch.randn(m, args.k, device="cuda"), rec)
        out = torch.empty(m, args.n, dtype=torch.bfloat16, device="cuda")
        for ev in ("none", "a_last_b_first"):
            cfg = GemmConfig(128, 128, 128, 8, 8, 3, ev)
            for _ in range(2):
                gemm_triton(a, b, cfg, out=out)
            torch.cuda.synchronize()
            print(f"M={m} {cfg.key()}", file=sys.stderr)


if __name__ == "__main__":
    main()
