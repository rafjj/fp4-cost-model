"""Device description and NVML telemetry.

Everything the cost model needs to know about the GPU lives in ``DeviceInfo``,
read from the driver at runtime so the same code serves the 5060 Ti, a rented
5090, or an RTX PRO card in the transfer pilot.
"""

from __future__ import annotations

import os
import platform
import subprocess
import warnings
from dataclasses import asdict, dataclass

import torch


@dataclass
class DeviceInfo:
    name: str
    capability: str
    sm_count: int
    l2_bytes: int
    smem_per_sm: int
    smem_per_block_optin: int
    regs_per_sm: int
    max_threads_per_sm: int
    total_mem_bytes: int
    driver: str
    torch: str
    triton: str
    cuda: str
    hostname: str
    max_sm_clock_mhz: int = -1      # NVML's maximum; the card sustains less (5060 Ti: 3090 max, ~2500-2600 under load)
    max_mem_clock_mhz: int = -1
    power_limit_w: float = -1.0     # enforced limit; a rented host may set it below the default
    default_power_limit_w: float = -1.0

    def as_dict(self):
        return asdict(self)


def device_info(index: int = 0) -> DeviceInfo:
    import triton

    p = torch.cuda.get_device_properties(index)
    return DeviceInfo(
        name=p.name,
        capability=f"sm_{p.major}{p.minor}",
        sm_count=p.multi_processor_count,
        l2_bytes=getattr(p, "L2_cache_size", 0),
        smem_per_sm=getattr(p, "shared_memory_per_multiprocessor", 0),
        smem_per_block_optin=getattr(p, "shared_memory_per_block_optin", 0),
        regs_per_sm=getattr(p, "regs_per_multiprocessor", 65536),
        max_threads_per_sm=getattr(p, "max_threads_per_multi_processor", 1536),
        total_mem_bytes=p.total_memory,
        driver=_driver_version(),
        torch=torch.__version__,
        triton=triton.__version__,
        cuda=str(torch.version.cuda),
        hostname=platform.node(),
        **_nvml_limits(index),
    )


def nvml_handle(pynvml, index: int = 0):
    """The NVML handle of CUDA device ``index``.

    NVML numbers GPUs physically and ignores CUDA_VISIBLE_DEVICES, which may hold indices or
    UUIDs (cloud instances often set CUDA_VISIBLE_DEVICES=GPU-...). The UUID that CUDA reports for
    the device names the same GPU in both worlds, so it is tried first. The fallback maps a
    numeric CUDA_VISIBLE_DEVICES entry to a physical index, or looks a UUID entry up directly.
    """
    try:
        uuid = str(torch.cuda.get_device_properties(index).uuid)
        return pynvml.nvmlDeviceGetHandleByUUID(uuid if uuid.startswith(("GPU-", "MIG-")) else "GPU-" + uuid)
    except Exception:
        pass
    visible = [v.strip() for v in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",") if v.strip()]
    entry = visible[index] if index < len(visible) else str(index)
    if entry.isdigit():
        return pynvml.nvmlDeviceGetHandleByIndex(int(entry))
    return pynvml.nvmlDeviceGetHandleByUUID(entry)


def _nvml_limits(index: int = 0) -> dict:
    """Maximum clocks and power limits from NVML (no root needed); -1 where unavailable."""
    out = {}
    try:
        import pynvml

        pynvml.nvmlInit()
        h = nvml_handle(pynvml, index)
        for key, fn in [("max_sm_clock_mhz", lambda: pynvml.nvmlDeviceGetMaxClockInfo(h, pynvml.NVML_CLOCK_SM)),
                        ("max_mem_clock_mhz", lambda: pynvml.nvmlDeviceGetMaxClockInfo(h, pynvml.NVML_CLOCK_MEM)),
                        ("power_limit_w", lambda: pynvml.nvmlDeviceGetEnforcedPowerLimit(h) / 1000.0),
                        ("default_power_limit_w", lambda: pynvml.nvmlDeviceGetPowerManagementDefaultLimit(h) / 1000.0)]:
            try:
                out[key] = fn()
            except Exception:
                pass
    except Exception:
        pass
    return out


def _driver_version() -> str:
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=10,
        )
        return out.stdout.strip().splitlines()[0]
    except Exception:
        return "unknown"


class Telemetry:
    """Thin NVML wrapper. Degrades to no-ops if NVML is unavailable (e.g. CPU interpreter runs),
    with a warning: without telemetry the sweep's clock checks pass every sample and the clock rule
    has no clocks to judge."""

    def __init__(self, index: int = 0):
        self.ok = False
        try:
            import pynvml

            pynvml.nvmlInit()
            self._nv = pynvml
            self._h = nvml_handle(pynvml, index)
            self.ok = True
        except Exception as e:
            warnings.warn(f"NVML telemetry disabled ({type(e).__name__}: {e}); clock, power and throttle "
                          "columns will be -1 and the clock rule cannot run", RuntimeWarning, stacklevel=2)

    def sample(self) -> dict:
        if not self.ok:
            return {"sm_clock_mhz": -1, "mem_clock_mhz": -1, "temp_c": -1, "power_w": -1.0, "throttle": -1,
                    "pstate": -1, "fan_pct": -1}
        nv, h = self._nv, self._h
        try:
            throttle = nv.nvmlDeviceGetCurrentClocksEventReasons(h)
        except Exception:
            throttle = -1
        try:
            pstate = nv.nvmlDeviceGetPerformanceState(h)  # 0 = max performance ... 8+ = idle
        except Exception:
            pstate = -1
        try:
            fan = nv.nvmlDeviceGetFanSpeed(h)  # % of max; 0 when the zero-RPM fans are stopped
        except Exception:
            fan = -1
        return {
            "sm_clock_mhz": nv.nvmlDeviceGetClockInfo(h, nv.NVML_CLOCK_SM),
            "mem_clock_mhz": nv.nvmlDeviceGetClockInfo(h, nv.NVML_CLOCK_MEM),
            "temp_c": nv.nvmlDeviceGetTemperature(h, nv.NVML_TEMPERATURE_GPU),
            "power_w": nv.nvmlDeviceGetPowerUsage(h) / 1000.0,
            "throttle": throttle,
            "pstate": pstate,
            "fan_pct": fan,
        }
