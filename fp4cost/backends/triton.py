"""Triton backend: the kernels in fp4cost.kernels."""

from __future__ import annotations

from ..kernels.gemm import GemmConfig, gemm_config_space, gemm_grid_size, gemm_triton
from ..kernels.quantize import QuantConfig, quant_config_space, quant_grid_size, quantize_triton
from .base import Backend, KernelInfo


class TritonBackend(Backend):
    name = "triton"

    def config_space(self, family, recipe):
        return gemm_config_space(recipe.group) if family == "gemm" else quant_config_space(recipe)

    def config_fields(self, family):
        cls = GemmConfig if family == "gemm" else QuantConfig
        return list(cls.__dataclass_fields__)

    def quantize(self, x, recipe, cfg, *, global_scale, out, rot, seed=0):
        return quantize_triton(x, recipe, cfg, global_scale=global_scale, out=out, rot=rot, seed=seed)

    def gemm(self, a, b, cfg, *, out, alpha=None):
        return gemm_triton(a, b, cfg, out=out, alpha=alpha)

    def grid_size(self, family, shape, cfg):
        if family == "gemm":
            return gemm_grid_size(shape["M"], shape["N"], cfg)
        return quant_grid_size(shape["M"], shape["K"], cfg)

    def kernel_info(self, compiled, cfg):
        return KernelInfo(threads_per_cta=32 * cfg.num_warps,
                          n_regs=getattr(compiled, "n_regs", -1),
                          n_spills=getattr(compiled, "n_spills", -1),
                          shared_bytes=getattr(getattr(compiled, "metadata", None), "shared", -1))
