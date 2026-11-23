"""Day-1 environment check. Run this first on the 5060 Ti.

    python scripts/check_env.py

Checks: GPU is sm_120, torch/Triton versions, FP8 dtype support, clock-lock
status, and that the quantizer and GEMM compile and match the reference on a
small problem. Writes results/env.json for the run log.
"""

import json
import os
import subprocess
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import torch  # noqa: E402


def main():
    if not torch.cuda.is_available():
        sys.exit("No CUDA device visible. (For CPU-only logic tests use: TRITON_INTERPRET=1 pytest)")

    from fp4cost.harness.device import device_info, Telemetry
    from fp4cost.kernels.gemm import DEFAULT_GEMM_CONFIG, gemm_triton
    from fp4cost.kernels.quantize import DEFAULT_QUANT_CONFIG, quantize_triton
    from fp4cost.reference import Recipe, gemm_reference, quantize

    dev = device_info()
    print(json.dumps(dev.as_dict(), indent=2))
    if dev.capability not in ("sm_120", "sm_121"):
        print(f"WARNING: expected sm_120, got {dev.capability}. Results will not be comparable.")
    print("NVML:", Telemetry().sample())

    # Clock locking (needs root). We don't run it for you; we only report.
    q = subprocess.run(["nvidia-smi", "--query-gpu=clocks.sm,clocks.max.sm,clocks_event_reasons.active",
                        "--format=csv"], capture_output=True, text=True)
    print(q.stdout)
    print("To try locking clocks (root):  sudo nvidia-smi -lgc <f>,<f>   e.g. 2400,2400")
    print("To undo:                       sudo nvidia-smi -rgc\n")

    results = {"device": dev.as_dict(), "checks": {}}
    torch.manual_seed(0)
    x = torch.randn(256, 4096, device="cuda", dtype=torch.bfloat16)
    for r in [Recipe("mxfp4", "rn"), Recipe("nvfp4", "rn"), Recipe("mxfp4", "rn", 32), Recipe("nvfp4", "rn", 16)]:
        try:
            q, _ = quantize_triton(x, r, DEFAULT_QUANT_CONFIG)
            ref = quantize(x, r, global_scale=q.global_scale)
            bad = (q.packed != ref.packed).float().mean().item()
            msg = f"code mismatch {bad:.2e}"
            ok = bad <= (1e-3 if r.hadamard else 0)
        except Exception as e:
            ok, msg = False, f"{type(e).__name__}: {e}"
        results["checks"][f"quant/{r.tag()}"] = {"ok": ok, "msg": msg}
        print(f"quant {r.tag():20s} {'OK  ' if ok else 'FAIL'} {msg}")

    for fmt in ("mxfp4", "nvfp4"):
        r = Recipe(fmt, "rn")
        try:
            a = quantize(torch.randn(512, 4096, device="cuda"), r)
            b = quantize(torch.randn(768, 4096, device="cuda"), r)
            c, _ = gemm_triton(a, b, DEFAULT_GEMM_CONFIG)
            ref = gemm_reference(a, b)
            rel = ((c.double() - ref).norm() / ref.norm()).item()
            ok, msg = rel < 1e-2, f"rel err {rel:.2e}"
        except Exception as e:
            ok, msg = False, f"{type(e).__name__}: {str(e)[:300]}"
        results["checks"][f"gemm/{fmt}"] = {"ok": ok, "msg": msg}
        print(f"gemm  {fmt:20s} {'OK  ' if ok else 'FAIL'} {msg}")

    print("\nNext: python scripts/check_native_path.py  (is the GEMM really native FP4?)")
    os.makedirs("results", exist_ok=True)
    with open("results/env.json", "w") as f:
        json.dump(results, f, indent=2)


if __name__ == "__main__":
    main()
