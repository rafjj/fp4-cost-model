"""Kernel backends. A backend supplies kernels, their config spaces and compiled-kernel info;
inputs, the reference, correctness checks and timing are shared (fp4cost.harness).

Adding one: implement Backend (set `families` to what it supports) and register it in BACKENDS.
tests/test_backends.py then runs the interface and sweep tests on it automatically; declare how
many kernels it launches per timed call in that file's KERNELS_PER_CALL.
"""

from .base import Backend, KernelInfo
from .triton import TritonBackend

BACKENDS: dict[str, type[Backend]] = {"triton": TritonBackend}


def get_backend(name: str) -> Backend:
    if name not in BACKENDS:
        raise ValueError(f"unknown backend {name!r}; available: {sorted(BACKENDS)}")
    return BACKENDS[name]()


__all__ = ["BACKENDS", "Backend", "KernelInfo", "TritonBackend", "get_backend"]
