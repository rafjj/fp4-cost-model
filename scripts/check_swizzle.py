"""Feasibility check for the swizzled scale layout (open question "scale layout", before D41).

    python scripts/check_swizzle.py            # ~5 min, GEMM load variants (before D41)
    python scripts/check_swizzle.py --quant    # ~1 min, quantizer store: row vs swz (D41 kernels)

The layout cuBLASLt, CUTLASS (sm_100 and sm_120) and QuTLASS use for block scales: atoms of
128 rows x 4 scale columns stored as 512 contiguous bytes, element (r, c) of an atom at
(r % 32) * 16 + (r // 32) * 4 + c; atoms row-block-major; rows padded to 128, columns to 4.

Three variants of the Triton GEMM's scale load, same kernel otherwise:
  SW=0  row-major [rows, K/G] (today's kernel)
  SW=1  swizzled, element addresses computed per (row, scale column): works for every tile
  SW=2  swizzled, whole atoms loaded flat and un-swizzled with reshape/permute (the Triton
        Blackwell tutorial's way); only for BLOCK_M % 128 == 0 and (BLOCK_K / G) % 4 == 0

Checks, per variant: (1) the PTX still has the block_scale mma (native path) and the SASS
OMMA.SF, (2) the output is bit-identical to SW=0 (which is checked against the reference
by the sweep), (3) a rough CUPTI timing with the clean L2 flush, variants interleaved in
random order. The timing is a feasibility signal, not sweep data.
"""

import os
import random
import re
import statistics
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import torch  # noqa: E402
import triton  # noqa: E402
import triton.language as tl  # noqa: E402

from fp4cost.harness.timing import L2Flusher, time_samples  # noqa: E402
from fp4cost.kernels.gemm import EVICT_POLICIES, GemmConfig  # noqa: E402
from fp4cost.reference import Recipe, quantize  # noqa: E402

sys.path.insert(0, os.path.dirname(__file__))
from check_native_path import sass_of  # noqa: E402


def swizzle(scales: torch.Tensor) -> tuple[torch.Tensor, int]:
    """[R, C] scales -> flat swizzled uint8 buffer and the padded column-atom count."""
    s = scales.view(torch.uint8)
    r, c = s.shape
    rp, cp = triton.cdiv(r, 128) * 128, triton.cdiv(c, 4) * 4
    p = torch.zeros((rp, cp), dtype=torch.uint8, device=s.device)
    p[:r, :c] = s
    # r = rb*128 + i*32 + j, col = cb*4 + cc  ->  offset ((rb*CB + cb)*32 + j)*16 + i*4 + cc
    p = p.view(rp // 128, 4, 32, cp // 4, 4).permute(0, 3, 2, 1, 4).contiguous()
    return p.view(-1), cp // 4


def unswizzle(flat: torch.Tensor, r: int, c: int) -> torch.Tensor:
    rp, cp = triton.cdiv(r, 128) * 128, triton.cdiv(c, 4) * 4
    p = flat.view(rp // 128, cp // 4, 32, 4, 4).permute(0, 3, 2, 1, 4).reshape(rp, cp)
    return p[:r, :c]


@triton.jit
def _load_scales(s_ptr, rows, k_iter, stride_s, CB, n_rows,
                 GROUP: tl.constexpr, BLOCK_R: tl.constexpr, BLOCK_K: tl.constexpr,
                 SW: tl.constexpr, EV: tl.constexpr):
    NS: tl.constexpr = BLOCK_K // GROUP
    if SW == 0:
        cols = k_iter * NS + tl.arange(0, NS)
        return tl.load(s_ptr + rows[:, None] * stride_s + cols[None, :],
                       mask=rows[:, None] < n_rows, other=0, eviction_policy=EV)
    elif SW == 1:
        cols = k_iter * NS + tl.arange(0, NS)
        r = rows[:, None]
        c = cols[None, :]
        off = ((r // 128) * CB + c // 4) * 512 + (r % 32) * 16 + ((r // 32) % 4) * 4 + c % 4
        return tl.load(s_ptr + off, eviction_policy=EV)   # rows are padded to 128: in bounds
    else:
        RB: tl.constexpr = BLOCK_R // 128
        CBT: tl.constexpr = NS // 4
        rb0 = (tl.min(rows) // 128)
        # atoms of this tile: rows rb0..rb0+RB-1, column atoms k_iter*CBT .. +CBT-1, each 512 B
        a_rb = tl.arange(0, RB)
        a_cb = tl.arange(0, CBT)
        a_in = tl.arange(0, 512)
        base = ((rb0 + a_rb[:, None, None]) * CB + k_iter * CBT + a_cb[None, :, None]) * 512 + a_in[None, None, :]
        flat = tl.load(s_ptr + base, eviction_policy=EV)                  # [RB, CBT, 512]
        x = tl.reshape(flat, (RB, CBT, 32, 4, 4))                          # [rb, cb, j, i, c]
        x = tl.permute(x, (0, 3, 2, 1, 4))                                 # [rb, i, j, cb, c]
        return tl.reshape(x, (BLOCK_R, NS))


@triton.jit
def _gemm_sw(a_ptr, b_ptr, sa_ptr, sb_ptr, c_ptr, alpha_ptr, M, N, K,
             stride_am, stride_bn, stride_sam, stride_sbn, stride_cm, CBA, CBB,
             GROUP: tl.constexpr, HAS_ALPHA: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
             BLOCK_K: tl.constexpr, GROUP_M: tl.constexpr, EV_A: tl.constexpr, EV_B: tl.constexpr,
             SW: tl.constexpr):
    pid = tl.program_id(0)
    num_m = tl.cdiv(M, BLOCK_M)
    num_n = tl.cdiv(N, BLOCK_N)
    tiles_per_group = GROUP_M * num_n
    group_id = pid // tiles_per_group
    first_m = group_id * GROUP_M
    group_rows = min(num_m - first_m, GROUP_M)
    pid_m = first_m + (pid % tiles_per_group) % group_rows
    pid_n = (pid % tiles_per_group) // group_rows
    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    rkp = tl.arange(0, BLOCK_K // 2)
    a_ptrs = a_ptr + rm[:, None] * stride_am + rkp[None, :]
    b_ptrs = b_ptr + rn[:, None] * stride_bn + rkp[None, :]
    m_mask = rm[:, None] < M
    n_mask = rn[:, None] < N
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for ki in range(0, tl.cdiv(K, BLOCK_K)):
        a = tl.load(a_ptrs, mask=m_mask, other=0, eviction_policy=EV_A)
        b = tl.load(b_ptrs, mask=n_mask, other=0, eviction_policy=EV_B)
        sa = _load_scales(sa_ptr, rm, ki, stride_sam, CBA, M, GROUP, BLOCK_M, BLOCK_K, SW, EV_A)
        sb = _load_scales(sb_ptr, rn, ki, stride_sbn, CBB, N, GROUP, BLOCK_N, BLOCK_K, SW, EV_B)
        if HAS_ALPHA:
            sa = sa.to(tl.float8e4nv, bitcast=True)
            sb = sb.to(tl.float8e4nv, bitcast=True)
        acc = tl.dot_scaled(a, sa, "e2m1", tl.trans(b), sb, "e2m1", acc)
        a_ptrs += BLOCK_K // 2
        b_ptrs += BLOCK_K // 2
    if HAS_ALPHA:
        acc = acc * tl.load(alpha_ptr)
    c_ptrs = c_ptr + rm[:, None] * stride_cm + rn[None, :]
    tl.store(c_ptrs, acc.to(tl.bfloat16), mask=m_mask & (rn[None, :] < N))


def make_run(a, b, cfg: GemmConfig, sw: int, out, alpha):
    m, k = a.shape
    n = b.shape[0]
    g = a.recipe.group
    if sw == 0:
        sa, sb, cba, cbb = a.scales.view(torch.uint8), b.scales.view(torch.uint8), 0, 0
        ssa, ssb = sa.stride(0), sb.stride(0)
    else:
        sa, cba = swizzle(a.scales)
        sb, cbb = swizzle(b.scales)
        ssa = ssb = 0
    grid = (triton.cdiv(m, cfg.BLOCK_M) * triton.cdiv(n, cfg.BLOCK_N),)
    is_nv = a.recipe.fmt == "nvfp4"

    def run():
        return _gemm_sw[grid](a.packed, b.packed, sa, sb, out, alpha if is_nv else out, m, n, k,
                              a.packed.stride(0), b.packed.stride(0), ssa, ssb, out.stride(0), cba, cbb,
                              GROUP=g, HAS_ALPHA=int(is_nv), BLOCK_M=cfg.BLOCK_M, BLOCK_N=cfg.BLOCK_N,
                              BLOCK_K=cfg.BLOCK_K, GROUP_M=cfg.GROUP_M,
                              EV_A=EVICT_POLICIES[cfg.EVICT][0], EV_B=EVICT_POLICIES[cfg.EVICT][1],
                              SW=sw, num_warps=cfg.num_warps, num_stages=cfg.num_stages)
    return run


def asm_facts(ck) -> dict:
    ptx = ck.asm.get("ptx", "")
    sass = sass_of(ck)
    return {"block_scale_ptx": "block_scale" in ptx,
            "omma_sf": len(re.findall(r"OMMA\.SF", sass)),
            "ldg": len(re.findall(r"\bLDG\.", sass)), "lds": len(re.findall(r"\bLDS", sass)),
            "ldgsts": len(re.findall(r"LDGSTS", sass)), "shfl": len(re.findall(r"SHFL", sass)),
            "regs": ck.n_regs, "spills": ck.n_spills}


CONFIGS = [
    GemmConfig(128, 128, 128, 8, 8, 3),   # the default; full atoms for MXFP4 (4 cols) and NVFP4 (8)
    GemmConfig(128, 128, 256, 8, 8, 2),
    GemmConfig(128, 64, 128, 8, 4, 3),
    GemmConfig(64, 128, 128, 8, 4, 3),    # A tile is half an atom: SW=2 not applicable
    GemmConfig(16, 64, 128, 1, 4, 3),     # decode-style tile
    GemmConfig(32, 128, 64, 1, 4, 4),     # MXFP4 BLOCK_K=64: 2 scale cols, partial atom
]
SHAPES = [(1, 4096, 4096), (16, 14336 * 2, 4096), (512, 6144, 4096), (2048, 28672, 4096), (4096, 4096, 14336)]


def main():
    random.seed(0)
    torch.manual_seed(0)
    flush = L2Flusher(torch.cuda.get_device_properties(0).L2_cache_size)
    print(f"{'recipe':6} {'shape':>18} {'config':26} sw  native omma  ldg  lds  shfl regs  bitexact  med_us  vs_sw0")
    rows = []
    for fmt in ("mxfp4", "nvfp4"):
        rec = Recipe(fmt, "rn")
        for (m, n, k) in SHAPES:
            a = quantize(torch.randn(m, k, device="cuda"), rec)
            b = quantize(torch.randn(n, k, device="cuda"), rec)
            # the swizzle round-trips exactly (pure index permutation)
            for q in (a, b):
                flat, _ = swizzle(q.scales)
                assert torch.equal(unswizzle(flat, *q.scales.shape), q.scales.view(torch.uint8))
            alpha = (1.0 / (a.global_scale.float() * b.global_scale.float())).reshape(1) if fmt == "nvfp4" else None
            for cfg in CONFIGS:
                if k % cfg.BLOCK_K:
                    continue
                ns = cfg.BLOCK_K // rec.group
                variants = [0, 1] + ([2] if cfg.BLOCK_M % 128 == 0 and cfg.BLOCK_N % 128 == 0 and ns % 4 == 0 else [])
                outs, runs, facts = {}, {}, {}
                for sw in variants:
                    out = torch.empty((m, n), dtype=torch.bfloat16, device="cuda")
                    run = make_run(a, b, cfg, sw, out, alpha)
                    try:
                        ck = run()
                    except Exception as e:  # compile failure is a result here
                        print(f"{fmt:6} {m}x{n}x{k:>6} {cfg.key():26} {sw}   FAILED {type(e).__name__}: {str(e)[:120]}")
                        continue
                    torch.cuda.synchronize()
                    outs[sw], runs[sw], facts[sw] = out, run, asm_facts(ck)
                # interleaved timing, 30 reps each, random order, clean flush, CUPTI
                sched = [sw for sw in runs for _ in range(30)]
                random.shuffle(sched)
                for sw in runs:
                    for _ in range(3):
                        runs[sw]()
                torch.cuda.synchronize()
                ts = time_samples([runs[sw] for sw in sched], flush)
                med = {sw: statistics.median(t.kernel_us for s2, t in zip(sched, ts) if s2 == sw) for sw in runs}
                for sw in runs:
                    f = facts[sw]
                    exact = torch.equal(outs[sw].view(torch.int16), outs[0].view(torch.int16)) if 0 in outs else None
                    r = {"fmt": fmt, "shape": f"{m}x{n}x{k}", "config": cfg.key(), "sw": sw, **f,
                         "bitexact": exact, "med_us": med[sw], "vs_sw0": med[sw] / med[0] if 0 in med else float("nan")}
                    rows.append(r)
                    print(f"{fmt:6} {r['shape']:>18} {cfg.key():26} {sw}   {str(f['block_scale_ptx']):6} {f['omma_sf']:4} "
                          f"{f['ldg']:4} {f['lds']:4} {f['shfl']:4} {f['regs']:4}  {str(exact):8} {med[sw]:8.1f}  {r['vs_sw0']:.3f}")
                del outs, runs
            del a, b
            torch.cuda.empty_cache()
    import pandas as pd
    df = pd.DataFrame(rows)
    os.makedirs("results/logs", exist_ok=True)
    df.to_csv("results/logs/check_swizzle.csv", index=False)
    print("\nall native:", bool(df["block_scale_ptx"].all() and (df["omma_sf"] > 0).all()),
          "| all bit-exact:", bool(df["bitexact"].all()))
    print(df.groupby(["fmt", "sw"])["vs_sw0"].describe(percentiles=[0.5])[["count", "min", "50%", "max"]])


def main_quant():
    """Quantizer: the D41 kernel writing row-major vs swizzled scales, same configs, interleaved."""
    import pandas as pd
    from fp4cost.kernels.quantize import QuantConfig, quantize_triton
    from fp4cost.reference import swz_numel
    from fp4cost.harness.sweep import check_quant
    random.seed(0)
    torch.manual_seed(0)
    flush = L2Flusher(torch.cuda.get_device_properties(0).L2_cache_size)
    base = [(1, 32, 1), (16, 64, 2), (16, 256, 4), (64, 128, 8), (8, 1024, 8), (32, 512, 8)]
    rows = []
    for fmt in ("mxfp4", "nvfp4"):
        rec = Recipe(fmt, "rn")
        for m, k in [(1, 4096), (512, 4096), (8192, 4096), (8192, 14336)]:
            x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
            ref = quantize(x, rec)
            gs = ref.global_scale
            q = torch.empty((m, k // 2), dtype=torch.uint8, device="cuda")
            sd = torch.float8_e4m3fn if fmt == "nvfp4" else torch.uint8
            bufs = {"row": torch.empty((m, k // rec.group), dtype=sd, device="cuda"),
                    "swz": torch.zeros(swz_numel(m, k // rec.group), dtype=torch.uint8, device="cuda").view(sd)}
            for bm, bk, w in base:
                if bk < rec.group or bm * bk < 32 * w:
                    continue
                runs = {}
                for lay in ("row", "swz"):
                    cfg = QuantConfig(bm, bk, w, lay)
                    fn = (lambda c=cfg, l=lay: quantize_triton(x, rec, c, global_scale=gs, out=(q, bufs[l])))
                    qt, _ = fn()
                    ok, msg = check_quant(qt, ref, x, rec)
                    assert ok, (fmt, m, k, cfg.key(), msg)
                    runs[lay] = fn
                sched = [l for l in runs for _ in range(30)]
                random.shuffle(sched)
                for l in runs:
                    runs[l]()
                torch.cuda.synchronize()
                ts = time_samples([runs[l] for l in sched], flush)
                med = {l: statistics.median(t.kernel_us for l2, t in zip(sched, ts) if l2 == l) for l in runs}
                r = {"fmt": fmt, "shape": f"{m}x{k}", "config": f"m{bm}_k{bk}_w{w}",
                     "row_us": round(med["row"], 2), "swz_us": round(med["swz"], 2),
                     "swz_vs_row": round(med["swz"] / med["row"], 3)}
                rows.append(r)
                print(r)
    df = pd.DataFrame(rows)
    df.to_csv("results/logs/check_swizzle_quant.csv", index=False)
    best = df.groupby(["fmt", "shape"]).agg(best_row=("row_us", "min"), best_swz=("swz_us", "min"))
    best["ratio"] = (best["best_swz"] / best["best_row"]).round(3)
    print(best)
    print(df.groupby("fmt")["swz_vs_row"].describe(percentiles=[0.5])[["min", "50%", "max"]])


if __name__ == "__main__":
    main_quant() if "--quant" in sys.argv else main()
