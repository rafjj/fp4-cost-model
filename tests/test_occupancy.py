"""features.ctas_per_sm against hand-checked cases and, on a GPU, against the CUDA driver."""

import pytest

from fp4cost import features

DEV = {"capability": "sm_120", "max_threads_per_sm": 1536, "regs_per_sm": 65536, "smem_per_sm": 102400}


@pytest.mark.parametrize("warps,regs,want", [
    (8, 46, 5),    # 46 -> 48 regs/thread per warp: 1536/warp, 10 warps per sub-partition, 40 warps
    (2, 48, 20),   # 1536/warp: per sub-partition floor gives 40 warps, not 42 (65536 // 1536)
    (1, 80, 24),   # 2560/warp: 6 per sub-partition x 4 = 24 warps (whole-SM floor would say 25)
    (8, 255, 1),   # 256 regs/thread: 8192/warp, 2 per sub-partition, 8 warps
    (16, 128, 1),  # exactly 65536 regs per block
    (16, 129, 0),  # 136 regs/thread x 512 threads > 65536: cannot launch
    (3, 168, 4),   # 5376/warp: 3 per sub-partition x 4 = 12 warps -> 4 CTAs of 3 warps
    (9, 200, 0),   # 6400/warp: 9 warps = 57600 fits, but the hardware check rounds to 12 warps = 76800
    (1, 257, 0),   # over the per-thread limit
])
def test_register_limit(warps, regs, want):
    assert features.regs_ctas_per_sm(warps, regs, DEV) == want


def test_shared_memory_rounding():
    # 47 KB + 1 KB reserved, already 128-aligned: 102400 // 49152 = 2
    assert features.ctas_per_sm(4, 32, 47 * 1024, DEV) == 2
    # 1 byte over a 128 multiple rounds up a whole unit
    assert features.ctas_per_sm(4, 32, 32 * 1024 + 1, DEV) == 102400 // (33 * 1024 + 128)


def test_cta_cap_sm120():
    assert features.ctas_per_sm(1, 16, 0, DEV) == 24


# ---------------------------------------------------------------- GPU: compare with the driver

torch = pytest.importorskip("torch")
gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")


def _driver_occ(compiled, num_warps):
    import cuda.bindings.driver as drv

    compiled._init_handles()
    err, n = drv.cuOccupancyMaxActiveBlocksPerMultiprocessor(compiled.function, 32 * num_warps,
                                                             compiled.metadata.shared)
    assert err == drv.CUresult.CUDA_SUCCESS
    return n


@pytest.fixture(scope="module")
def dev():
    from fp4cost.harness.device import device_info

    return device_info().as_dict()


@gpu
def test_quant_kernels_match_driver(dev):
    from fp4cost.kernels.quantize import QuantConfig, quantize_triton
    from fp4cost.reference import Recipe

    x = torch.randn(256, 1024, device="cuda")
    rec = Recipe("nvfp4", "rn")
    for cfg in [QuantConfig(1, 32, 1), QuantConfig(8, 32, 1), QuantConfig(4, 256, 2), QuantConfig(16, 128, 4),
                QuantConfig(16, 256, 8), QuantConfig(32, 256, 16)]:
        _, k = quantize_triton(x, rec, cfg)
        assert features.ctas_per_sm(cfg.num_warps, k.n_regs, k.metadata.shared, dev) == _driver_occ(k, cfg.num_warps), cfg


@gpu
def test_gemm_kernels_match_driver(dev):
    from fp4cost.kernels.gemm import GemmConfig, gemm_triton
    from fp4cost.reference import Recipe, quantize

    rec = Recipe("mxfp4", "rn", 0, "ocp")
    a = quantize(torch.randn(256, 1024, device="cuda"), rec)
    b = quantize(torch.randn(256, 1024, device="cuda"), rec)
    for cfg in [GemmConfig(16, 32, 64, 1, 4, 2), GemmConfig(64, 64, 128, 8, 4, 3), GemmConfig(128, 128, 128, 8, 8, 3),
                GemmConfig(128, 256, 64, 8, 8, 2), GemmConfig(32, 128, 256, 1, 4, 4)]:
        _, k = gemm_triton(a, b, cfg)
        assert k.metadata.shared > 0
        assert features.ctas_per_sm(cfg.num_warps, k.n_regs, k.metadata.shared, dev) == _driver_occ(k, cfg.num_warps), cfg


@gpu
def test_triton_n_regs_matches_driver():
    # the occupancy features read n_regs from the compiled kernel; on Triton 3.9 it is an attribute
    # of the kernel (not of .metadata). A rename would silently give -1 and drop the register limit.
    import cuda.bindings.driver as drv

    from fp4cost.backends import get_backend
    from fp4cost.kernels.gemm import GemmConfig
    from fp4cost.reference import Recipe, quantize

    b = get_backend("triton")
    rec = Recipe("mxfp4", "rn", 0, "ocp")
    a = quantize(torch.randn(256, 1024, device="cuda"), rec)
    for cfg in [GemmConfig(16, 32, 64, 1, 4, 2), GemmConfig(128, 128, 128, 8, 8, 3)]:
        out = torch.empty(256, 256, dtype=torch.bfloat16, device="cuda")
        _, k = b.gemm(a, a, cfg, out=out)
        ki = b.kernel_info(k, cfg)
        k._init_handles()
        err, n = drv.cuFuncGetAttribute(drv.CUfunction_attribute.CU_FUNC_ATTRIBUTE_NUM_REGS, k.function)
        assert err == drv.CUresult.CUDA_SUCCESS
        assert ki.n_regs > 0 and ki.n_regs == n, (cfg, ki.n_regs, n)
        assert ki.shared_bytes > 0 and ki.n_spills >= 0
