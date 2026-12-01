"""Fuzzing: kernels and the reference on many seeded inputs, including adversarial ones.

Bit-exact for round-to-nearest (Hadamard: <= 0.1% codes, from FP32 accumulation order).
More seeds: FP4_FUZZ_SEEDS=2000 pytest tests/test_fuzz.py
"""

import dataclasses
import os

import pytest
import torch

from fp4cost.harness.sweep import check_quant
from fp4cost.inputs import CHECK_KINDS, input_seed, make_input
from fp4cost.reference import (Recipe, apply_hadamard, nv_global_encode_scale, quantize, rotation_matrix, swz_numel,
                               to_layout)

N_SEEDS = int(os.environ.get("FP4_FUZZ_SEEDS", "120"))
KINDS = sorted(set(CHECK_KINDS))
RN_RECIPES = [Recipe("mxfp4", "rn", 0, "ocp"), Recipe("mxfp4", "rn", 0, "ceil"), Recipe("nvfp4", "rn", 0, "ocp"),
              Recipe("mxfp4", "rn", 32, "ocp"), Recipe("nvfp4", "rn", 16, "ocp")]
gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")


@pytest.mark.parametrize("kind", KINDS)
def test_inputs_are_reproducible_and_finite(kind):
    a = make_input(32, 256, 1234, kind, "cpu", 32)
    b = make_input(32, 256, 1234, kind, "cpu", 32)
    assert a.dtype == torch.bfloat16 and torch.equal(a.view(torch.int16), b.view(torch.int16))
    assert torch.isfinite(a.float()).all()
    assert not torch.equal(a, make_input(32, 256, 1235, kind, "cpu", 32)) or kind == "special"


def test_input_seed_is_stable():
    s = {"M": 128, "K": 4096}
    assert input_seed(s, "nvfp4-rn", 3) == input_seed(dict(s), "nvfp4-rn", 3)
    assert input_seed(s, "nvfp4-rn", 3) != input_seed(s, "nvfp4-rn", 4)
    assert input_seed(s, "nvfp4-rn", 3) == 7799579852360654847  # fixed across runs and machines


def test_ties_kind_hits_rounding_midpoints():
    x = make_input(16, 256, 7, "ties", "cpu", 32).float()
    q = quantize(x, Recipe("mxfp4", "rn", 0, "ocp"))
    mids = torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0])
    from fp4cost.reference import pow2
    blocks = x.reshape(16, 8, 32)
    scaled = (blocks * pow2(127 - q.scales.to(torch.int32))[..., None]).abs()
    assert torch.isin(scaled, mids).float().mean() > 0.3  # lots of exact ties


def _kernel_inputs(recipe, x):
    src = apply_hadamard(x, recipe.hadamard) if recipe.hadamard else x
    gs = nv_global_encode_scale(src) if recipe.fmt == "nvfp4" else None
    rot = rotation_matrix(recipe.hadamard, 0, "cuda").contiguous() if recipe.hadamard else None
    return gs, rot


@gpu
@pytest.mark.parametrize("recipe", RN_RECIPES, ids=lambda r: r.tag())
def test_fuzz_quantize_kernel_matches_reference(recipe):
    from fp4cost.backends import get_backend
    b = get_backend("triton")
    space = b.config_space("quant", recipe)
    picks = [space[0], space[len(space) // 2], space[-1]]
    # every pick in both scale layouts (D41)
    cfgs = [dataclasses.replace(c, LAYOUT=lay) for c in picks for lay in ("row", "swz")]
    m, k = 200, 512            # 200 rows: a partial 128-row swizzle atom
    failures = []
    for i in range(N_SEEDS):
        kind = KINDS[i % len(KINDS)]
        x = make_input(m, k, input_seed({"M": m, "K": k}, "fuzz-" + recipe.tag(), i), kind, "cuda", recipe.group)
        gs, rot = _kernel_inputs(recipe, x)
        ref = quantize(x, recipe, global_scale=gs)
        for cfg in cfgs:
            if k % cfg.BLOCK_K:
                continue
            q_buf = torch.empty((m, k // 2), dtype=torch.uint8, device="cuda")
            s_dtype = torch.float8_e4m3fn if recipe.fmt == "nvfp4" else torch.uint8
            s_buf = (torch.full((swz_numel(m, k // recipe.group),), 0xA5, dtype=torch.uint8, device="cuda")
                     .view(s_dtype) if cfg.LAYOUT == "swz"
                     else torch.empty((m, k // recipe.group), device="cuda", dtype=s_dtype))
            q, _ = b.quantize(x, recipe, cfg, global_scale=gs, out=(q_buf, s_buf), rot=rot)
            ok, msg = check_quant(q, ref, x, recipe)
            if not ok:
                failures.append((i, kind, cfg.key(), msg))
    assert not failures, f"{len(failures)} failures, first: {failures[:3]}"


@gpu
@pytest.mark.parametrize("recipe", RN_RECIPES, ids=lambda r: r.tag())
def test_fuzz_reference_cpu_equals_gpu(recipe):
    m, k = 32, 512
    for i in range(N_SEEDS // 4):
        kind = KINDS[i % len(KINDS)]
        x = make_input(m, k, input_seed({"M": m, "K": k}, "ref-" + recipe.tag(), i), kind, "cpu", recipe.group)
        qc, qg = quantize(x, recipe), quantize(x.cuda(), recipe)
        same_codes = (qc.packed == qg.packed.cpu()).float().mean().item()
        same_scales = (qc.scales.view(torch.uint8) == qg.scales.view(torch.uint8).cpu()).float().mean().item()
        tol = 1e-3 if recipe.hadamard else 0.0  # Hadamard: matmul accumulation order differs by device
        assert 1 - same_codes <= tol and 1 - same_scales <= tol, (i, kind, same_codes, same_scales)


# Addressing and masking bugs show up with swizzling, deeper pipelines, asymmetric tiles and
# shapes that are not tile multiples, so the GEMM fuzz covers all of those.
GEMM_FUZZ_CONFIGS = [
    "m16_n32_k64_g1_w4_s2",     # smallest tile, no swizzle, 2 stages
    "m64_n128_k128_g8_w4_s3",   # M < N, swizzle, 3 stages
    "m128_n64_k256_g8_w8_s3",   # M > N, deep K per iteration
    "m64_n32_k256_g8_w4_s4",    # 4 stages
    "m32_n256_k64_g8_w8_s3",    # very wide N
    "m128_n128_k128_g8_w8_s3",  # the default config
    "m64_n128_k128_g8_w4_s3_ealb",  # L2 eviction hints (EVICT knob, D29)
    # swizzled scale layout (D41): per-element loads on small, asymmetric and default tiles,
    # whole-atom loads on the tiles that allow them
    "m16_n32_k64_g1_w4_s2_swz",
    "m64_n128_k128_g8_w4_s3_swz",
    "m128_n128_k128_g8_w8_s3_swz",
    "m128_n128_k128_g8_w8_s3_swz_atom",
    "m128_n128_k256_g8_w8_s2_ealb_swz_atom",
]
GEMM_FUZZ_SHAPES = [
    (64, 64, 512),     # tile multiples
    (200, 136, 768),   # tails in M and N; BLOCK_M=16 gives 13 tile rows, a partial GROUP_M=8 group
    (13, 300, 512),    # M below every BLOCK_M; N tail for every BLOCK_N
    (1, 256, 512),     # single-row decode (D37): one row in a 16-row mma tile
]


@gpu
@pytest.mark.parametrize("fmt", ["mxfp4", "nvfp4"])
@pytest.mark.parametrize("cfg_key", GEMM_FUZZ_CONFIGS)
def test_fuzz_gemm_kernel_matches_reference(fmt, cfg_key):
    from fp4cost.backends import get_backend
    from fp4cost.harness.sweep import check_gemm
    from fp4cost.reference import dequantize
    b = get_backend("triton")
    recipe = Recipe(fmt, "rn", 0, "ocp")
    space = {c.key(): c for c in b.config_space("gemm", recipe)}
    assert cfg_key in space, f"{cfg_key} is not in the {fmt} config space"
    cfg = space[cfg_key]
    failures = []
    for m, n, k in GEMM_FUZZ_SHAPES:
        shape = {"M": m, "N": n, "K": k}
        for i in range(max(len(KINDS), N_SEEDS // 24)):     # every input kind at least once
            kind = KINDS[i % len(KINDS)]
            a = quantize(make_input(m, k, input_seed(shape, "fa", i), kind, "cuda", recipe.group), recipe)
            bb = quantize(make_input(n, k, input_seed(shape, "fb", i), kind, "cuda", recipe.group), recipe)
            da, db = dequantize(a).double(), dequantize(bb).double()
            a, bb = to_layout(a, cfg.scale_layout), to_layout(bb, cfg.scale_layout)
            # poison the output so a tile the kernel never writes cannot pass by accident
            out = torch.full((m, n), float("nan"), dtype=torch.bfloat16, device="cuda")
            c, _ = b.gemm(a, bb, cfg, out=out)
            ok, msg = check_gemm(c, da @ db.T, da.abs() @ db.abs().T, k)   # element-wise bound
            if not ok:
                failures.append(((m, n, k), i, kind, msg))
    assert not failures, f"{len(failures)} failures, first: {failures[:3]}"


@gpu
def test_gemm_rejects_k_not_multiple_of_block_k():
    # the K loop has no mask; the wrapper must refuse instead of reading past the row
    from fp4cost.kernels.gemm import GemmConfig, gemm_triton
    recipe = Recipe("mxfp4", "rn", 0, "ocp")
    a = quantize(make_input(64, 320, 1, "randn", "cuda", 32), recipe)
    with pytest.raises(AssertionError, match="multiple of BLOCK_K"):
        gemm_triton(a, a, GemmConfig(64, 64, 256, 8, 4, 3))


def test_check_gemm_catches_localised_errors():
    # the norm check alone passes one unwritten tile in a wide output; the element-wise bound must not
    from fp4cost.harness.sweep import check_gemm
    torch.manual_seed(0)
    k = 64                                     # the sweep checks 256 rows; gate_up has N = 28672
    a, b = torch.randn(256, k, dtype=torch.float64), torch.randn(28672, k, dtype=torch.float64)
    ref, absp = a @ b.T, a.abs() @ b.abs().T
    good = ref.to(torch.bfloat16)
    assert check_gemm(good, ref, absp, k)[0]                   # BF16 rounding of the exact result passes
    tile = good.clone()
    tile[:16, -32:] = 0
    assert check_gemm(tile, ref)[0]                            # norm check alone misses it...
    ok, msg = check_gemm(tile, ref, absp, k)
    assert not ok and "bad_elements=" in msg                   # ...the element-wise bound does not
    one = good.clone()
    one[5, 7] = -one[5, 7]
    assert not check_gemm(one, ref, absp, k)[0]                # a single sign flip
    nan = good.clone()
    nan[0, 0] = float("nan")
    assert not check_gemm(nan, ref, absp, k)[0]


@pytest.mark.parametrize("m", [1, 200, 256, 257, 300, 2048, 8192, 8200])
def test_gemm_check_rows_cover_every_16_row_block(m):
    # every 16-row block has a checked row (every tile of every config is checked), the tail too
    from fp4cost.harness.sweep import CHECK_ROW_BLOCK, CHECK_ROWS, gemm_check_rows
    rows = gemm_check_rows(m, seed=123)
    assert len(rows) >= min(m, CHECK_ROWS)
    assert torch.equal(rows, rows.unique()) and int(rows.min()) >= 0 and int(rows.max()) < m
    blocks = set((rows // CHECK_ROW_BLOCK).tolist())
    assert blocks == set(range(-(-m // CHECK_ROW_BLOCK)))
    assert torch.equal(rows, gemm_check_rows(m, seed=123))          # seeded
    if len(rows) < m:                                               # a sample, not every row
        assert not torch.equal(rows, gemm_check_rows(m, seed=124))

