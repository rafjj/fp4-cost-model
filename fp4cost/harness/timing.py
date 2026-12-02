"""Low-level timing: L2 flushing and CUDA-event measurement of a single launch.

Protocol (from the plan):
  * flush L2 before every timed launch in "cold" mode (read a buffer >= 2x L2, leaving L2 clean: D33)
  * time one launch per sample with CUDA events; many samples per config
  * the caller randomizes the order of (config, repetition) samples
  * report median and spread, never the mean or the minimum alone

Two timers:
  * CUPTI (the default, decision D17): the GPU's own start/end of each kernel, ~32 ns
    resolution. A sample's time is the sum of the durations of the kernels launched inside its
    profiler range: kernel execution only, without launch overhead.
  * CUDA events (the fallback, and recorded alongside): measured on the 5060 Ti at 10.24 us for
    a kernel CUPTI times at 4.8 us. Events include launch overhead that is about the same for
    every config, which compresses ratios toward 1, and step in ~1 us.
"""

from __future__ import annotations

import statistics
from bisect import bisect_right
from dataclasses import dataclass

import torch


FLUSH_MODES = ("clean", "dirty")


class L2Flusher:
    """Evict the previous launch's data from L2 before a timed launch (decision D33).

    "clean" (the default): read a buffer >= 2x L2 that is written once, here, and never again.
    The previous kernel's dirty lines are written back during the flush, and the timed kernel
    starts with an L2 full of clean lines it doesn't need.

    "dirty" (the old flush, kept for the diagnostic): write the buffer with zero_(). The timed
    kernel then starts with an L2 full of dirty lines and pays for their write-back; the penalty
    depends on the config (1.02x-1.41x measured), so it changed rankings, not just times.
    """

    def __init__(self, l2_bytes: int, device="cuda", mode: str = "clean"):
        if mode not in FLUSH_MODES:
            raise ValueError(f"flush mode {mode!r} not in {FLUSH_MODES}")
        self.mode = mode
        size = max(2 * l2_bytes, 64 * 1024 * 1024)
        size -= size % 16
        self.buf = torch.zeros(size, dtype=torch.int8, device=device)
        self._words = self.buf.view(torch.int32)
        self._out = torch.zeros((), dtype=torch.int64, device=device)
        if str(device).startswith("cuda"):
            torch.cuda.synchronize()

    def __call__(self):
        if self.mode == "clean":
            torch.sum(self._words, dim=0, out=self._out)
        else:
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


_RANGE = "fp4s_"


@dataclass
class Sample:
    kernel_us: float   # CUPTI: summed device time of the kernels in this sample (nan if unavailable)
    event_us: float    # CUDA events around the same call
    n_kernels: int     # kernels attributed to the sample (-1 if CUPTI unavailable)


def time_samples(calls, flush: L2Flusher | None, after_each=None, use_cupti: bool = True) -> list[Sample]:
    """Run ``calls`` in order (one sample each, L2 flushed before each in cold mode) and time
    each with CUPTI and CUDA events. ``after_each(i)`` runs after sample i has finished (the
    sweep reads NVML there). Falls back to events only if the profiler can't be used."""
    events = []
    prof = None
    if use_cupti:
        try:
            from torch.profiler import ProfilerActivity, profile, record_function
            prof = profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA])
            prof.__enter__()
        except Exception:
            prof = None
    try:
        for i, fn in enumerate(calls):
            if flush is not None:
                flush()
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            if prof is not None:
                with record_function(f"{_RANGE}{i}"):
                    fn()
            else:
                fn()
            end.record()
            end.synchronize()
            events.append(start.elapsed_time(end) * 1000.0)
            if after_each is not None:
                after_each(i)
    finally:
        if prof is not None:
            prof.__exit__(None, None, None)
    kern = _attribute_kernels(prof, len(calls)) if prof is not None else None
    if kern is None:
        return [Sample(float("nan"), e, -1) for e in events]
    return [Sample(k[0] if k[1] > 0 else float("nan"), e, k[1]) for k, e in zip(kern, events)]


def _device_events_kineto(prof):
    """(name, start_us, end_us) of every GPU-side event, read straight from the raw Kineto results.

    Same values as prof.events() (the timestamps are computed exactly as torch builds them, and
    the same names are dropped), without building one Python FunctionEvent per event: those cost
    ~40 KB each, several GB for a full shape's 62,400 samples, which ran the overnight sweep out
    of RAM (decision D44). Returns None if this torch has no raw results to read.
    """
    from torch.autograd import DeviceType
    from torch.autograd.profiler_util import _filter_name
    res = getattr(getattr(prof, "profiler", None), "kineto_results", None)
    if res is None:
        return None
    t_start = res.trace_start_ns()
    out = []
    for ke in res.events():
        if ke.device_type() != DeviceType.CUDA:
            continue
        name = ke.name()
        if _filter_name(name) or getattr(ke, "is_hidden_event", lambda: False)():
            continue
        out.append((name, (ke.start_ns() - t_start) / 1000, (ke.end_ns() - t_start) / 1000))
    return out


def _device_events_fe(prof):
    """The same list built from prof.events() (the original path; kept to test the lean one)."""
    from torch.autograd import DeviceType
    return [(fe.name, fe.time_range.start, fe.time_range.end)
            for fe in prof.events() if fe.device_type == DeviceType.CUDA]


def _attribute_kernels(prof, n: int, device_events=None):
    """Per sample (sum of kernel us, kernel count), from the GPU-side copies of the sample ranges.

    PyTorch links ranges only to kernels launched through its own operators (Triton's launcher
    and C++ extensions bypass that), so kernels are assigned by time instead: a kernel belongs
    to sample i if it starts inside sample i's window on the GPU timeline.
    """
    evs = None
    try:
        evs = (device_events or _device_events_kineto)(prof)
    except Exception:
        evs = None  # e.g. a torch release that renamed the raw-results API: use the old path
    if evs is None:
        try:
            evs = _device_events_fe(prof)
        except Exception:
            return None
    windows = {}
    kernels = []
    for name, start, end in evs:
        if name.startswith(_RANGE):
            idx = int(name[len(_RANGE):])
            windows[idx] = (start, end)
        else:
            kernels.append((start, end - start))
    if len(windows) < n:
        return None
    order = sorted(range(n), key=lambda i: windows[i][0])
    starts = [windows[i][0] for i in order]
    out = [[0.0, 0] for _ in range(n)]
    for t0, dur in kernels:
        j = bisect_right(starts, t0) - 1
        if j < 0:
            continue
        i = order[j]
        if t0 <= windows[i][1]:
            out[i][0] += dur
            out[i][1] += 1
    return [tuple(o) for o in out]
