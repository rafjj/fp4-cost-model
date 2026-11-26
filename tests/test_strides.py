"""Kernels on strided and misaligned views: padded rows, odd row strides, base pointers off the
16-byte alignment Triton specialises on. The harness passes contiguous tensors, but a real caller
may hand over a column slice of a fused buffer (e.g. q out of a fused QKV output)."""

import pytest
import torch

from fp4cost.harness.sweep import check_gemm, check_quant
from fp4cost.inputs import make_input
from fp4cost.reference import Recipe, dequantize, nv_global_encode_scale, quantize

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")

RECIPES = [Recipe("mxfp4", "rn", 0, "ocp"), Recipe("nvfp4", "rn", 0, "ocp")]
# (extra columns, column offset): padded rows with aligned base; odd row stride with a base pointer
# off 16-byte alignment
LAYOUTS = [(64, 0), (3, 1), (13, 5)]


def _view(t: torch.Tensor, extra: int, off: int) -> torch.Tensor:
    """t copied into a wider buffer: same values, row stride t.shape[1] + extra, offset off."""
    big = torch.zeros((t.shape[0], t.shape[1] + extra), dtype=t.dtype, device=t.device)
    v = big[:, off:off + t.shape[1]]
    v.copy_(t)
    return v


@pytest.mark.parametrize("recipe", RECIPES, ids=lambda r: r.tag())
@pytest.mark.parametrize("extra,off", LAYOUTS)
def test_quantizer_on_strided_views(recipe, extra, off):
    from fp4cost.kernels.quantize import QuantConfig, quantize_triton
    m, k = 50, 512                                   # 50 rows: a tail for every BLOCK_M > 2
    x = _view(make_input(m, k, 11, "randn", "cuda", recipe.group), extra, off)
    assert not x.is_contiguous()
    gs = nv_global_encode_scale(x) if recipe.fmt == "nvfp4" else None
    ref = quantize(x.contiguous(), recipe, global_scale=gs)
    s_dtype = torch.float8_e4m3fn if recipe.fmt == "nvfp4" else torch.uint8
    for cfg in [QuantConfig(1, 64, 1), QuantConfig(16, 128, 4), QuantConfig(32, 256, 8)]:
        q = _view(torch.zeros((m, k // 2), dtype=torch.uint8, device="cuda"), extra, off)
        s = _view(torch.zeros((m, k // recipe.group), dtype=s_dtype, device="cuda"), extra, off)
        out, _ = quantize_triton(x, recipe, cfg, global_scale=gs, out=(q, s))
        ok, msg = check_quant(out, ref, x, recipe)
        assert ok, (cfg, msg)


@pytest.mark.parametrize("recipe", RECIPES, ids=lambda r: r.tag())
@pytest.mark.parametrize("extra,off", LAYOUTS)
def test_gemm_on_strided_views(recipe, extra, off):
    from fp4cost.kernels.gemm import GemmConfig, gemm_triton
    m, n, k = 200, 136, 768
    a = quantize(make_input(m, k, 21, "randn", "cuda", recipe.group), recipe)
    b = quantize(make_input(n, k, 22, "randn", "cuda", recipe.group), recipe)
    da, db = dequantize(a).double(), dequantize(b).double()
    ref, absp = da @ db.T, da.abs() @ db.abs().T
    av = type(a)(_view(a.packed, extra, off), _view(a.scales, extra, off), a.recipe, a.global_scale)
    bv = type(b)(_view(b.packed, extra, off), _view(b.scales, extra, off), b.recipe, b.global_scale)
    for cfg in [GemmConfig(16, 32, 64, 1, 4, 2), GemmConfig(64, 128, 128, 8, 4, 3), GemmConfig(128, 64, 256, 8, 8, 3)]:
        big = torch.full((m, n + extra), float("nan"), dtype=torch.bfloat16, device="cuda")
        out = big[:, off:off + n]
        c, _ = gemm_triton(av, bv, cfg, out=out)
        ok, msg = check_gemm(c, ref, absp, k)
        assert ok, (cfg, msg)
        # nothing written outside the view: the padding columns are still NaN
        pad = torch.cat([big[:, :off], big[:, off + n:]], dim=1)
        assert torch.isnan(pad.float()).all(), cfg


def test_kernels_refuse_strided_columns():
    from fp4cost.kernels.gemm import DEFAULT_GEMM_CONFIG, gemm_triton
    from fp4cost.kernels.quantize import QuantConfig, quantize_triton
    rec = RECIPES[0]
    a = quantize(make_input(128, 512, 1, "randn", "cuda", 32), rec)
    wide = torch.zeros((128, 512), dtype=torch.uint8, device="cuda")
    strided = type(a)(wide[:, ::2], a.scales, a.recipe, a.global_scale)   # column stride 2
    with pytest.raises(AssertionError, match="contiguous columns"):
        gemm_triton(strided, a, DEFAULT_GEMM_CONFIG)
    x = make_input(64, 512, 2, "randn", "cuda", 32)
    q = torch.zeros((64, 512), dtype=torch.uint8, device="cuda")[:, ::2]
    s = torch.zeros((64, 16), dtype=torch.uint8, device="cuda")
    with pytest.raises(AssertionError, match="contiguous columns"):
        quantize_triton(x, rec, QuantConfig(16, 128, 4), out=(q, s))
