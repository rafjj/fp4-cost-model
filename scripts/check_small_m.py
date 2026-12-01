"""Correctness of the GEMM at decode-size M (M below every BLOCK_M), through the sweep's own
setup and check code: poisoned output, every row checked, element-wise bound (D26, D32).

    python scripts/check_small_m.py            # M = 1, 16, 32, 64 on the 4 Llama projections

Not a timing script. Covers every BLOCK_M in the config space, both GROUP_M extremes, both EVICT
values, both recipes and all 10 correctness inputs; prints one line per (recipe, shape).
"""

import argparse
import itertools
import sys

import torch

from fp4cost.backends import get_backend
from fp4cost.harness import sweep as S
from fp4cost.harness.device import device_info
from fp4cost.kernels.gemm import GemmConfig
from fp4cost.reference import Recipe
from fp4cost.shapes import LLAMA8B_LINEARS


def configs():
    out = []
    for bm, (bn, bk), gm, ev in itertools.product([16, 32, 64, 128], [(64, 128), (128, 256)], [1, 8],
                                                  ["none", "a_last_b_first"]):
        out.append(GemmConfig(bm, bn, bk, gm, 4 if bm <= 32 else 8, 3, ev))
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--m", type=int, nargs="+", default=[1, 16, 32, 64])
    p.add_argument("--inputs", type=int, default=10)
    args = p.parse_args()
    be, dev = get_backend("triton"), device_info()
    cfgs = configs()
    total_bad = 0
    for rec in (Recipe("mxfp4", "rn", 0, "ocp"), Recipe("nvfp4", "rn", 0, "ocp")):
        for (name, n, k), m in itertools.product(LLAMA8B_LINEARS, args.m):
            shape = {"M": m, "N": n, "K": k}
            assert S.gemm_check_rows(m, 0).tolist() == list(range(m))  # every row checked at small M
            bad = []
            for i in range(args.inputs):
                run, check, meta, grid = S._setup_gemm(be, "gemm", shape, rec, dev, i)
                for c in cfgs:
                    try:
                        ok, msg = check(c)
                    except Exception as e:  # an assert or launch failure is a finding too
                        ok, msg = False, f"{type(e).__name__}: {e}"
                    if not ok:
                        bad.append((i, c.key(), msg))
                del run, check
                torch.cuda.empty_cache()
            total_bad += len(bad)
            print(f"{rec.tag()} {name} M={m} N={n} K={k}: {len(cfgs)} configs x {args.inputs} inputs, "
                  f"{len(bad)} failed, regime {meta['regime']}, grid(m16_n64)={grid(cfgs[0])}", flush=True)
            for b in bad[:5]:
                print("   ", b, flush=True)
    print(f"TOTAL failures: {total_bad}")
    sys.exit(1 if total_bad else 0)


if __name__ == "__main__":
    main()
