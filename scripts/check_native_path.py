"""Is tl.dot_scaled lowering to native block-scaled MMA on this GPU, or emulating?

    python scripts/check_native_path.py [--dump results/asm]

Triton documents that dot_scaled falls back to upcasting FP4 to BF16 on
hardware without native support. That fallback gives correct answers at the
wrong speed, so a correctness check cannot catch it. This script compiles the
GEMM for each format and inspects the PTX/SASS:

  native   PTX contains an mma with "block_scale" (and e2m1 operands)
  emulated PTX has plain bf16/f16 mma and no block_scale mma

It also times the kernel against torch's BF16 matmul as a second signal:
native FP4 should be clearly faster than BF16 on a large GEMM.
The exact instruction spelling on sm_120 may vary between CUDA/Triton
versions, so the script prints every mma line it finds for you to judge.
"""

import argparse
import os
import re
import subprocess
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import torch  # noqa: E402


def sass_of(compiled) -> str:
    asm = getattr(compiled, "asm", {})
    if "sass" in asm:
        try:
            return asm["sass"]
        except Exception:
            pass
    cubin = asm.get("cubin")
    if not cubin:
        return ""
    with tempfile.NamedTemporaryFile(suffix=".cubin", delete=False) as f:
        f.write(cubin)
        path = f.name
    try:
        for tool in ("cuobjdump", "nvdisasm"):
            try:
                args = [tool, "-sass", path] if tool == "cuobjdump" else [tool, path]
                out = subprocess.run(args, capture_output=True, text=True, timeout=60)
                if out.returncode == 0:
                    return out.stdout
            except FileNotFoundError:
                continue
        return ""
    finally:
        os.unlink(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump", default="results/asm", help="directory for PTX/SASS dumps")
    args = ap.parse_args()

    from fp4cost.kernels.gemm import DEFAULT_GEMM_CONFIG, gemm_triton
    from fp4cost.reference import Recipe, quantize

    os.makedirs(args.dump, exist_ok=True)
    m = n = k = 4096
    verdicts = {}
    for fmt in ("mxfp4", "nvfp4"):
        r = Recipe(fmt, "rn")
        a = quantize(torch.randn(m, k, device="cuda"), r)
        b = quantize(torch.randn(n, k, device="cuda"), r)
        try:
            _, ck = gemm_triton(a, b, DEFAULT_GEMM_CONFIG)
        except Exception as e:
            print(f"{fmt}: failed to compile/run: {type(e).__name__}: {str(e)[:400]}")
            verdicts[fmt] = "error"
            continue
        ptx = ck.asm.get("ptx", "")
        sass = sass_of(ck)
        open(os.path.join(args.dump, f"gemm_{fmt}.ptx"), "w").write(ptx)
        if sass:
            open(os.path.join(args.dump, f"gemm_{fmt}.sass"), "w").write(sass)

        mma_lines = sorted({ln.strip() for ln in ptx.splitlines() if re.search(r"\bmma\b|\bmma\.", ln)})
        block_scale = [ln for ln in mma_lines if "block_scale" in ln]
        print(f"\n=== {fmt} ===")
        print(f"distinct PTX mma instructions ({len(mma_lines)}):")
        for ln in mma_lines[:10]:
            print("   ", ln[:160])
        if sass:
            sass_mma = sorted({re.sub(r"\s+", " ", ln.split(";")[0]).strip()
                               for ln in sass.splitlines() if "MMA" in ln})
            print(f"distinct SASS *MMA* lines ({len(sass_mma)}), first few:")
            for ln in sass_mma[:6]:
                print("   ", ln[:160])
        else:
            print("(no SASS: install cuobjdump/nvdisasm from the CUDA toolkit to see it)")

        # speed signal vs BF16 cuBLAS
        def bench(fn, iters=20):
            for _ in range(3):
                fn()
            torch.cuda.synchronize()
            s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            s.record()
            for _ in range(iters):
                fn()
            e.record()
            e.synchronize()
            return s.elapsed_time(e) / iters

        xa = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
        xb = torch.randn(n, k, device="cuda", dtype=torch.bfloat16)
        t_fp4 = bench(lambda: gemm_triton(a, b, DEFAULT_GEMM_CONFIG))
        t_bf16 = bench(lambda: xa @ xb.T)
        tflops = 2 * m * n * k / (t_fp4 * 1e-3) / 1e12
        print(f"FP4 Triton: {t_fp4:.3f} ms ({tflops:.0f} TFLOP/s)  |  BF16 cuBLAS: {t_bf16:.3f} ms  "
              f"|  ratio {t_bf16 / t_fp4:.2f}x")

        if block_scale:
            verdicts[fmt] = "native (block_scale mma found)"
        elif mma_lines:
            verdicts[fmt] = "LIKELY EMULATED (mma present, no block_scale)"
        else:
            verdicts[fmt] = "unknown (no mma in PTX; inspect the dump)"

    print("\nVerdicts:")
    for fmt, v in verdicts.items():
        print(f"  {fmt}: {v}")
    print(f"PTX/SASS written to {args.dump}/")
    print("If emulated: use the CUTLASS sm_120 block-scaled GEMM for family C (see docs/decision-log.md, D2).")


if __name__ == "__main__":
    main()
