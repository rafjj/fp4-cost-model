"""Triton kernels vs the reference.

On a GPU:   pytest tests/test_kernels.py
On CPU:     TRITON_INTERPRET=1 pytest tests/test_kernels.py   (slow, small shapes)

Known interpreter artifacts (not kernel bugs), handled below:
  * fp32 -> float8_e4m3 conversion drops the carry when rounding crosses a
    power of two, so a few NVFP4 block scales differ. On CPU we therefore
    require exact codes only in groups whose scale matches the reference.
  * the interpreter decodes dot_scaled scales as E8M0 only, so the NVFP4 GEMM
    is skipped on CPU.
"""

import os

import pytest
import torch

from fp4cost.kernels.gemm import GemmConfig, gemm_config_space, gemm_triton
from fp4cost.kernels.quantize import QuantConfig, quant_config_space, quantize_triton
from fp4cost.reference import Recipe, apply_hadamard, dequantize, gemm_reference, quantize

INTERPRET = os.environ.get("TRITON_INTERPRET") == "1"
if not INTERPRET and not torch.cuda.is_available():
    pytest.skip("needs a GPU or TRITON_INTERPRET=1", allow_module_level=True)
DEV = "cpu" if INTERPRET else "cuda"

RN_RECIPES = [
    Recipe("mxfp4", "rn", 0, "ocp"),
    Recipe("mxfp4", "rn", 0, "ceil"),
    Recipe("nvfp4", "rn"),
    Recipe("mxfp4", "rn", 32, "ocp"),
    Recipe("nvfp4", "rn", 16),
]
QCONFIGS = [QuantConfig(1, 64, 1), QuantConfig(16, 128, 4), QuantConfig(4, 256, 2)]


def _x(m=40, k=512, seed=0):
    torch.manual_seed(seed)
    x = torch.randn(m, k) * 2
    x[1, :50] *= 40  # outliers
    x[2] = 0         # an all-zero row
    return x.to(torch.bfloat16).to(DEV)


@pytest.mark.parametrize("recipe", RN_RECIPES, ids=lambda r: r.tag())
@pytest.mark.parametrize("cfg", QCONFIGS, ids=lambda c: c.key())
def test_quantize_rn_matches_reference(recipe, cfg):
    if recipe.hadamard and (cfg.BLOCK_M * cfg.BLOCK_K) // recipe.hadamard < 16:
        pytest.skip("config excluded from the space for this recipe")
    x = _x()
    q, _ = quantize_triton(x, recipe, cfg)
    ref = quantize(x, recipe, global_scale=q.global_scale)
    s_ok = q.scales.view(torch.uint8) == ref.scales.view(torch.uint8)
    if recipe.fmt == "nvfp4" and INTERPRET:
        assert s_ok.float().mean() > 0.9
        g = recipe.group
        code_ok = (q.packed == ref.packed).reshape(x.shape[0], -1, g // 2).all(-1)
        assert torch.all(code_ok | ~s_ok), "codes differ in a group whose scale matches"
    else:
        tol = 1e-3 if recipe.hadamard else 0.0
        assert (~s_ok).float().mean() <= tol
        assert (q.packed != ref.packed).float().mean() <= tol


@pytest.mark.parametrize("recipe", [Recipe("mxfp4", "sr", 0, "ceil"), Recipe("nvfp4", "sr")], ids=lambda r: r.tag())
def test_quantize_sr_is_unbiased(recipe):
    # MXFP4 uses the "ceil" scale here: the OCP scale clips the block tail to 6,
    # which biases SR downward by design (a recipe interaction worth measuring in RQ3).
    torch.manual_seed(1)
    x = (torch.rand(64, 512) * 4 + 0.1).to(torch.bfloat16).to(DEV)  # positive, so bias can't cancel by sign
    r = recipe
    deqs = [dequantize(quantize_triton(x, r, QuantConfig(16, 128, 4), seed=s)[0]) for s in range(16)]
    mean = torch.stack(deqs).mean(0)
    bias = ((mean - x.float()).mean() / x.float().mean()).abs().item()
    assert bias < 5e-3
    # and different seeds really give different roundings
    assert not torch.equal(deqs[0], deqs[1])


def test_quantize_hadamard_sr_runs():
    x = _x()
    q, _ = quantize_triton(x, Recipe("nvfp4", "sr", 16), QuantConfig(16, 128, 4))
    target = apply_hadamard(x.float(), 16)
    rel = ((dequantize(q) - target).norm() / target.norm()).item()
    assert rel < 0.3


def test_config_spaces_are_nonempty_and_valid():
    for r in RN_RECIPES:
        space = quant_config_space(r)
        assert space and all(c.BLOCK_K % r.group == 0 for c in space)
    assert len(gemm_config_space(32)) > 50


@pytest.mark.parametrize(
    "cfg", [GemmConfig(32, 32, 64, 1, 4, 2), GemmConfig(64, 32, 128, 8, 4, 3)], ids=lambda c: c.key()
)
@pytest.mark.parametrize("fmt", ["mxfp4", "nvfp4"])
def test_gemm_matches_reference(fmt, cfg):
    if fmt == "nvfp4" and INTERPRET:
        pytest.skip("interpreter decodes dot_scaled scales as E8M0 only")
    torch.manual_seed(0)
    r = Recipe(fmt, "rn")
    a = quantize(torch.randn(80, 256, device=DEV), r)   # M not a multiple of BLOCK_M: exercises masks
    b = quantize(torch.randn(72, 256, device=DEV), r)
    c, _ = gemm_triton(a, b, cfg)
    ref = gemm_reference(a, b)
    assert ((c.double() - ref).norm() / ref.norm()).item() < 1e-2


def test_gemm_evict_knob_keys_and_space():
    from fp4cost.kernels.gemm import EVICT_POLICIES, GemmConfig
    assert GemmConfig(128, 128, 128, 8, 8, 3).key() == "m128_n128_k128_g8_w8_s3"     # key unchanged without hints
    assert GemmConfig(128, 128, 128, 8, 8, 3, "a_last_b_first").key() == "m128_n128_k128_g8_w8_s3_ealb"
    space = gemm_config_space(32)
    assert {c.EVICT for c in space} == set(EVICT_POLICIES)
    base = {(c.key(), c.LAYOUT) for c in space if c.EVICT == "none"}
    assert {(c.key().replace("_ealb", ""), c.LAYOUT) for c in space if c.EVICT != "none"} == base   # every config has both


@pytest.mark.skipif(INTERPRET, reason="needs compiled PTX")
@pytest.mark.parametrize("stages", [1, 3])
def test_gemm_evict_hints_reach_ptx(stages):
    # the hint must survive into PTX, also on the pipelined cp.async path (num_stages > 1)
    rec = Recipe("mxfp4", "rn", 0, "ocp")
    a = quantize(torch.randn(128, 512, device=DEV), rec)
    for ev, want in [("none", False), ("a_last_b_first", True)]:
        _, ck = gemm_triton(a, a, GemmConfig(64, 64, 128, 8, 4, stages, ev))
        ptx = ck.asm["ptx"]
        assert ("createpolicy.fractional.L2::evict_first" in ptx) == want, ev
        assert ("createpolicy.fractional.L2::evict_last" in ptx) == want, ev
