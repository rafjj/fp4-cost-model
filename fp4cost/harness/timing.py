"""Low-level timing: L2 flushing and CUDA-event measurement of a single launch.

Protocol (from the plan):
  * flush L2 before every timed launch in "cold" mode (write a buffer >= 2x L2)
  * time one launch per sample with CUDA events; many samples per config
  * the caller randomizes the order of (config, repetition) samples
  * report median and spread, never the mean or the minimum alone

Event timing has a resolution of roughly 0.5-1 us. For kernels that run in
under ~5 us, treat results as coarse, or move to CUDA graphs / CUPTI later.
"""

from __future__ import annotations

import statistics
from dataclasses import dataclass

import torch


class L2Flusher:
    def __init__(self, l2_bytes: int, device="cuda"):
        size = max(2 * l2_bytes, 64 * 1024 * 1024)
        self.buf = torch.empty(size, dtype=torch.int8, device=device)

    def __call__(self):
        self.buf.zero_()


@dataclass
class Summary:
    median_us: float
    p10_us: float
    p90_us: float
    iqr_us: float
    n: int
    median_a_us: float  # even-indexed samples: split halves for the oracle noise guard
    median_b_us: float  # odd-indexed samples (interleaved in time with A, so drift hits both)

    @staticmethod
    def of(samples_us: list[float]) -> "Summary":
        s = sorted(samples_us)
        n = len(s)
        q = lambda f: s[min(n - 1, max(0, int(round(f * (n - 1)))))]  # noqa: E731
        a, b = samples_us[0::2], samples_us[1::2]
        half = lambda h: statistics.median(h) if h else float("nan")  # noqa: E731
        return Summary(statistics.median(s), q(0.10), q(0.90), q(0.75) - q(0.25), n, half(a), half(b))


def time_once(fn, flush: L2Flusher | None) -> float:
    """Time one call of ``fn`` in microseconds (GPU time between events)."""
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    if flush is not None:
        flush()
    start.record()
    fn()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) * 1000.0
