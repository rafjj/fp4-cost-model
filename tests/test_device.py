"""NVML handle lookup and the telemetry fallback (no GPU needed: NVML is faked)."""

import pytest

from fp4cost.harness import device


class FakeNvml:
    def __init__(self):
        self.calls = []

    def nvmlDeviceGetHandleByUUID(self, uuid):
        self.calls.append(("uuid", uuid))
        return ("uuid", uuid)

    def nvmlDeviceGetHandleByIndex(self, i):
        self.calls.append(("index", i))
        return ("index", i)


def _no_torch_uuid(monkeypatch):
    def boom(i):
        raise RuntimeError("no CUDA")
    monkeypatch.setattr(device.torch.cuda, "get_device_properties", boom)


def test_handle_from_cuda_uuid(monkeypatch):
    class Props:
        uuid = "024a14f1-22a0-7d4a-7a0c-387d92e77e7d"     # torch prints it without the GPU- prefix
    monkeypatch.setattr(device.torch.cuda, "get_device_properties", lambda i: Props())
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "3")
    nv = FakeNvml()
    assert device.nvml_handle(nv, 0) == ("uuid", "GPU-024a14f1-22a0-7d4a-7a0c-387d92e77e7d")


@pytest.mark.parametrize("visible,index,want", [
    ("GPU-aaaa,GPU-bbbb", 1, ("uuid", "GPU-bbbb")),   # cloud instances: UUIDs, not indices
    ("2,0", 0, ("index", 2)),                          # numeric: CUDA index 0 is physical GPU 2
    ("", 1, ("index", 1)),                             # unset: indices agree
])
def test_handle_fallback_reads_cuda_visible_devices(monkeypatch, visible, index, want):
    _no_torch_uuid(monkeypatch)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", visible)
    assert device.nvml_handle(FakeNvml(), index) == want


def test_telemetry_warns_when_nvml_fails(monkeypatch):
    def fail(nv, index):
        raise RuntimeError("NVML_ERROR_NOT_FOUND")
    monkeypatch.setattr(device, "nvml_handle", fail)
    with pytest.warns(RuntimeWarning, match="clock rule cannot run"):
        t = device.Telemetry()
    assert not t.ok and t.sample()["sm_clock_mhz"] == -1
