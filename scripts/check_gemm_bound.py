"""Validate check_gemm's element-wise bound (decision D26) on real sweep conditions.

No correct kernel may fail it. Runs 40 random configs x 4 Llama projections (M = 128) x 3 input
kinds x 2 formats through the sweep's own GEMM setup and prints the worst element relative to the
bound. Takes several minutes: run it in tmux with output to results/logs/.

    PYTHONPATH=. python scripts/check_gemm_bound.py > results/logs/check_gemm_bound.log 2>&1
"""
import random, re, warnings; warnings.filterwarnings("ignore")
import torch
from fp4cost.backends import get_backend
from fp4cost.harness import sweep as S
from fp4cost.harness.device import device_info
from fp4cost.reference import Recipe
from fp4cost.shapes import LLAMA8B_LINEARS

dev = device_info(); b = get_backend("triton")
worst, n, fails = 0.0, 0, []
for fmt in ["mxfp4", "nvfp4"]:
    rec = Recipe(fmt, "rn", 0, "ocp")
    space = b.config_space("gemm", rec)
    cfgs = random.Random(1).sample(space, 40)
    for name, N, K in LLAMA8B_LINEARS:
        for idx in (0, 1, 5):                                  # randn, ties, special inputs
            shape = {"M": 128, "N": N, "K": K}
            run, check, meta, grid = S._setup_gemm(b, "gemm", shape, rec, dev, idx)
            for cfg in cfgs:
                if K % cfg.BLOCK_K:
                    continue
                try:
                    ok, msg = check(cfg)
                except Exception as e:
                    print("ERR", fmt, name, cfg.key(), type(e).__name__, flush=True); continue
                n += 1
                w = float(re.search(r"worst=([\d.e+-]+|inf)x", msg).group(1))
                worst = max(worst, w)
                if not ok:
                    fails.append((fmt, name, idx, cfg.key(), msg)); print("FAIL", fails[-1], flush=True)
            del run, check; torch.cuda.empty_cache()
        print(f"{fmt} {name}: done, checks so far {n}, worst {worst:.3f}x bound", flush=True)
print(f"TOTAL checks={n} fails={len(fails)} worst={worst:.4f}x bound")
