"""Swizzled scale layout (D41): reference functions, config spaces, kernels bit-identical across layouts."""

import pytest
import torch

from fp4cost.kernels.gemm import GEMM_LAYOUTS, GemmConfig, atom_load_ok, gemm_config_space
from fp4cost.kernels.quantize import QuantConfig, quant_config_space
from fp4cost.reference import (Recipe, dequantize, quantize, swizzle_scales, swz_numel, to_layout,
                               unswizzle_scales)

gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")


@pytest.mark.parametrize("rows, cols", [(1, 128), (13, 7), (128, 4), (200, 18), (300, 448)])
@pytest.mark.parametrize("dtype", [torch.uint8, torch.float8_e4m3fn])
def test_swizzle_round_trips_and_pads(rows, cols, dtype):
    g = torch.Generator().manual_seed(rows * 1000 + cols)
    s = torch.randint(0, 255, (rows, cols), dtype=torch.uint8, generator=g)
    s = s.view(dtype)
    f = swizzle_scales(s)
    assert f.dtype == dtype and f.dim() == 1 and f.numel() == swz_numel(rows, cols)
    assert f.numel() % 512 == 0
    assert torch.equal(unswizzle_scales(f, rows, cols).view(torch.uint8), s.view(torch.uint8))
    # padding is zero: the valid bytes are exactly the input's bytes
    assert int(f.view(torch.uint8).to(torch.int64).sum()) == int(s.view(torch.uint8).to(torch.int64).sum())


def test_swizzle_matches_the_cublas_cutlass_formula():
    rows, cols = 256, 12
    s = torch.randint(0, 255, (rows, cols), dtype=torch.uint8, generator=torch.Generator().manual_seed(0))
    f = swizzle_scales(s)
    cb = 3                                         # 12 scale columns = 3 atoms of 4
    for r in range(rows):
        for c in range(cols):
            off = ((r // 128) * cb + c // 4) * 512 + (r % 32) * 16 + ((r // 32) % 4) * 4 + c % 4
            assert f[off] == s[r, c]


@pytest.mark.parametrize("fmt", ["mxfp4", "nvfp4"])
def test_to_layout_keeps_values(fmt):
    r = Recipe(fmt, "rn")
    q = quantize(torch.randn(200, 512), r)
    z = to_layout(q, "swz")
    assert z.layout == "swz" and z.packed is q.packed
    assert torch.equal(dequantize(z), dequantize(q))
    assert torch.equal(to_layout(z, "row").scales.view(torch.uint8), q.scales.view(torch.uint8))
    with pytest.raises(ValueError):
        to_layout(q, "colmajor")


def test_config_spaces_have_both_layouts():
    for group in (32, 16):
        space = gemm_config_space(group)
        base = {c.key() for c in space if c.LAYOUT == "row"}
        assert {c.LAYOUT for c in space} == set(GEMM_LAYOUTS)
        assert sum(c.LAYOUT == "swz" for c in space) == len(base)             # every config, both layouts
        atoms = [c for c in space if c.LAYOUT == "swz_atom"]
        assert atoms and all(atom_load_ok(c.BLOCK_M, c.BLOCK_N, c.BLOCK_K, group) for c in atoms)
    assert len(gemm_config_space(32)) == 2 * 1020 + 40 and len(gemm_config_space(16)) == 2 * 1020 + 76
    q = quant_config_space(Recipe("mxfp4", "rn"))
    assert sum(c.LAYOUT == "row" for c in q) == sum(c.LAYOUT == "swz" for c in q) == len(q) // 2


def test_row_layout_keeps_old_keys():
    assert GemmConfig(128, 128, 128, 8, 8, 3).key() == "m128_n128_k128_g8_w8_s3"
    assert GemmConfig(128, 128, 128, 8, 8, 3, "a_last_b_first", "swz_atom").key() == "m128_n128_k128_g8_w8_s3_ealb_swz_atom"
    assert QuantConfig(16, 256, 4).key() == "m16_k256_w4" and QuantConfig(16, 256, 4, "swz").key() == "m16_k256_w4_swz"


@gpu
def test_gemm_rejects_scales_in_the_wrong_layout():
    from fp4cost.kernels.gemm import gemm_triton
    r = Recipe("mxfp4", "rn")
    a = quantize(torch.randn(64, 256, device="cuda"), r)
    with pytest.raises(AssertionError, match="reads 'swz' scales"):
        gemm_triton(a, a, GemmConfig(64, 64, 128, 8, 4, 3, "none", "swz"))
    with pytest.raises(AssertionError, match="reads 'row' scales"):
        gemm_triton(to_layout(a, "swz"), to_layout(a, "swz"), GemmConfig(64, 64, 128, 8, 4, 3))


@gpu
@pytest.mark.parametrize("fmt", ["mxfp4", "nvfp4"])
def test_gemm_output_identical_in_every_layout(fmt):
    """Same tile, same accumulation order: the layout changes only where scales are read from."""
    from fp4cost.kernels.gemm import gemm_triton
    r = Recipe(fmt, "rn")
    a = quantize(torch.randn(300, 1024, device="cuda"), r)
    b = quantize(torch.randn(260, 1024, device="cuda"), r)
    base = GemmConfig(128, 128, 256, 8, 8, 2)
    c0, _ = gemm_triton(a, b, base)
    c0 = c0.clone()
    for lay in ("swz", "swz_atom"):
        cfg = GemmConfig(128, 128, 256, 8, 8, 2, "none", lay)
        c, _ = gemm_triton(to_layout(a, "swz"), to_layout(b, "swz"), cfg)
        assert torch.equal(c.view(torch.int16), c0.view(torch.int16)), lay
