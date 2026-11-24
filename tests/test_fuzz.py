"""Fuzzing: kernels and the reference on many seeded inputs, including adversarial ones.

Bit-exact for round-to-nearest (Hadamard: <= 0.1% codes, from FP32 accumulation order).
More seeds: FP4_FUZZ_SEEDS=2000 pytest tests/test_fuzz.py
"""

import os

import pytest
import torch

from fp4cost.harness.sweep import check_quant
from fp4cost.inputs import CHECK_KINDS, input_seed, make_input
from fp4cost.reference import Recipe, apply_hadamard, nv_global_encode_scale, quantize, rotation_matrix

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
    cfgs = [space[0], space[len(space) // 2], space[-1]]
    m, k = 64, 512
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
            s_buf = torch.empty((m, k // recipe.group), device="cuda",
                                dtype=torch.float8_e4m3fn if recipe.fmt == "nvfp4" else torch.uint8)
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


@gpu
@pytest.mark.parametrize("fmt", ["mxfp4", "nvfp4"])
def test_fuzz_gemm_kernel_matches_reference(fmt):
    from fp4cost.backends import get_backend
    from fp4cost.harness.sweep import check_gemm
    from fp4cost.reference import dequantize
    b = get_backend("triton")
    recipe = Recipe(fmt, "rn", 0, "ocp")
    cfg = b.config_space("gemm", recipe)[0]
    m, n, k = 64, 64, 512
    for i in range(max(10, N_SEEDS // 10)):
        kind = KINDS[i % len(KINDS)]
        a = quantize(make_input(m, k, input_seed({"M": m, "N": n, "K": k}, "fa", i), kind, "cuda", recipe.group), recipe)
        bb = quantize(make_input(n, k, input_seed({"M": m, "N": n, "K": k}, "fb", i), kind, "cuda", recipe.group), recipe)
        ref = dequantize(a).double() @ dequantize(bb).double().T
        c, _ = b.gemm(a, bb, cfg, out=torch.empty((m, n), dtype=torch.bfloat16, device="cuda"))
        ok, msg = check_gemm(c, ref)
        assert ok, (i, kind, msg)
