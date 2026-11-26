"""The backend interface.

A config is any object with key() -> str (unique within backend and family) and
as_dict() -> dict of its knobs (written to the CSV as cfg_<knob>). Configs from different
backends are never compared by key: the CSV's backend column keeps them apart.

launch functions return (result, compiled). A timed call should launch only the kernel(s) being
measured: anything else (allocations, small torch ops) is timed with it. compiled is whatever the backend needs for
kernel_info(): Triton's compiled kernel, or for CUDA the function attributes.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

FAMILIES = ("quant", "had_quant", "gemm")


@dataclass
class KernelInfo:
    threads_per_cta: int
    n_regs: int = -1        # per thread; -1 if unknown
    n_spills: int = -1
    shared_bytes: int = -1  # static + dynamic per CTA; -1 if unknown


class Backend(ABC):
    name: str = ""
    families: tuple[str, ...] = FAMILIES

    @abstractmethod
    def config_space(self, family: str, recipe) -> list:
        """Every config worth trying for this family/recipe. Illegal ones are recorded by the sweep."""

    @abstractmethod
    def config_fields(self, family: str) -> list[str]:
        """The knob names in as_dict(), in CSV column order (without the cfg_ prefix)."""

    @abstractmethod
    def quantize(self, x, recipe, cfg, *, global_scale, out, rot, seed: int = 0):
        """BF16 -> FP4 (+ optional fused Hadamard) into out=(packed, scales). Returns (QTensor, compiled).
        seed: the stochastic-rounding stream (recipe.rounding == "sr"); the same seed must give the
        same codes, a different seed different ones. Round-to-nearest ignores it."""

    @abstractmethod
    def gemm(self, a, b, cfg, *, out, alpha=None):
        """Block-scaled FP4 GEMM a @ b.T into out (BF16). Returns (out, compiled).
        alpha: precomputed 1 / (global_scale_a * global_scale_b) for NVFP4, so the timed call
        launches only the GEMM's own kernels."""

    @abstractmethod
    def grid_size(self, family: str, shape: dict, cfg) -> int:
        """Number of CTAs launched for this shape and config (for the wave features)."""

    @abstractmethod
    def kernel_info(self, compiled, cfg) -> KernelInfo:
        """Resources of the compiled kernel, for occupancy and the CSV."""
