"""Sanity tests for the reference quantizers (CPU only, no GPU or Triton needed)."""

import math

import pytest
import torch

from fp4cost.reference import (
    E2M1_GRID,
    Recipe,
    apply_hadamard,
    dequantize,
    e2m1_decode,
    e2m1_encode_rn,
    e2m1_encode_sr,
    gemm_reference,
    mx_scale_exponent,
    pack_nibbles,
    quantize,
    unpack_nibbles,
)


def test_grid_roundtrip_exact():
    vals = torch.cat([E2M1_GRID, -E2M1_GRID[1:]])
    assert torch.equal(e2m1_decode(e2m1_encode_rn(vals)), vals)


@pytest.mark.parametrize(
    "x,expected",
    [(0.25, 0.0), (0.75, 1.0), (1.25, 1.0), (1.75, 2.0), (2.5, 2.0), (3.5, 4.0), (5.0, 4.0), (100.0, 6.0), (-5.0, -4.0)],
)
def test_rn_ties_to_even_and_saturation(x, expected):
    assert e2m1_decode(e2m1_encode_rn(torch.tensor([x]))).item() == expected


def test_rn_is_nearest():
    x = torch.linspace(-7, 7, 10001)
    q = e2m1_decode(e2m1_encode_rn(x))
    grid = torch.cat([E2M1_GRID, -E2M1_GRID])
    best = (x[:, None] - grid[None]).abs().min(1).values
    assert torch.all((x.clamp(-6, 6) - q).abs() <= best + 1e-6)


def test_sr_unbiased_between_grid_points():
    torch.manual_seed(0)
    x = torch.tensor([0.3, 1.1, 2.6, 3.7, 4.9]).repeat(200_000, 1)
    q = e2m1_decode(e2m1_encode_sr(x, torch.rand_like(x)))
    assert torch.allclose(q.mean(0), x[0], atol=5e-3)


def test_pack_roundtrip():
    codes = torch.randint(0, 16, (8, 64), dtype=torch.uint8)
    assert torch.equal(unpack_nibbles(pack_nibbles(codes)), codes)


def test_mx_scale_modes():
    amax = torch.tensor([6.0, 7.0, 8.0, 9.0, 12.0, 1.0])
    ocp = mx_scale_exponent(amax, "ocp")
    ceil = mx_scale_exponent(amax, "ceil")
    # ceil never clips: amax / 2^e <= 6
    assert torch.all(amax / 2.0 ** ceil.float() <= 6)
    # ocp puts amax / 2^e in [4, 8)
    r = amax / 2.0 ** ocp.float()
    assert torch.all((r >= 4) & (r < 8))


def test_hadamard_preserves_dot_product():
    torch.manual_seed(0)
    a, b = torch.randn(4, 128), torch.randn(4, 128)
    for n in (16, 32):
        ra, rb = apply_hadamard(a, n, seed=3), apply_hadamard(b, n, seed=3)
        assert torch.allclose(ra @ rb.T, a @ b.T, atol=1e-4)


@pytest.mark.parametrize(
    "recipe",
    [Recipe("mxfp4", "rn", 0, "ocp"), Recipe("mxfp4", "rn", 0, "ceil"), Recipe("nvfp4", "rn"), Recipe("nvfp4", "rn", 16)],
    ids=lambda r: r.tag(),
)
def test_quantization_error_is_reasonable(recipe):
    torch.manual_seed(0)
    x = torch.randn(64, 256)
    target = apply_hadamard(x, recipe.hadamard) if recipe.hadamard else x
    err = (dequantize(quantize(x, recipe)) - target).norm() / target.norm()
    # FP4 on Gaussian data: roughly 8-12% relative error; NVFP4 should beat MXFP4
    assert err < (0.12 if recipe.fmt == "nvfp4" else 0.16), err.item()


def test_gemm_reference_close_to_bf16():
    torch.manual_seed(0)
    a, b = torch.randn(32, 256), torch.randn(48, 256)
    r = Recipe("nvfp4", "rn")
    c = gemm_reference(quantize(a, r), quantize(b, r))
    ref = a.double() @ b.double().T
    assert (c - ref).norm() / ref.norm() < 0.15


# ------------------------------------------------------------------ device-independent rounding

def test_nvfp4_scale_tie_uses_true_division():
    """27.625 / 6 * (2688 / 91) is exactly 136, the E4M3 tie between 128 and 144.
    With IEEE division the FP32 value stays 136.0 and rounds to even (128); a reciprocal
    multiply (PyTorch's tensor / scalar on CUDA) gives 136.00002 and 144. Seen on the GPU."""
    from fp4cost.reference import nv_global_encode_scale
    for dev in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
        x = torch.zeros(1, 32, device=dev)
        x[0, 0], x[0, 16] = 27.625, 91.0
        gs = nv_global_encode_scale(x)
        q = quantize(x, Recipe("nvfp4", "rn", 0, "ocp"), global_scale=gs)
        assert q.scales[0, 0].float().item() == 128.0, dev
        assert q.scales[0, 1].float().item() == 448.0, dev


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
@pytest.mark.parametrize("recipe", [Recipe("nvfp4", "rn", 0, "ocp"), Recipe("mxfp4", "rn", 0, "ocp"),
                                    Recipe("mxfp4", "rn", 0, "ceil")], ids=lambda r: r.tag())
def test_reference_is_bitwise_equal_on_cpu_and_gpu(recipe):
    """The reference must not depend on the device it runs on (bf16 inputs make FP32 ties common)."""
    g = torch.Generator().manual_seed(0)
    for _ in range(20):
        x = (torch.randn(64, 1024, generator=g) * torch.rand(64, 1, generator=g) * 30).to(torch.bfloat16)
        x[:2] *= 20
        qc = quantize(x, recipe)
        qg = quantize(x.cuda(), recipe)
        assert torch.equal(qc.scales.view(torch.uint8), qg.scales.view(torch.uint8).cpu())
        assert torch.equal(qc.packed, qg.packed.cpu())
