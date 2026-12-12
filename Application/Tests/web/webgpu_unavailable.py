"""Verify automatic CPU selection and the explicit WebGPU failure message."""

import torch
import TRex


expected_error = globals().get("EXPECTED_ERROR", "no WebGPU adapter available")
original_device = TRex.setting("gpu_torch_device")
original_index = int(TRex.setting("gpu_torch_device_index"))
try:
    assert not torch.webgpu.is_available(), "PyTorch reported WebGPU is still available"
    assert torch.webgpu.device_count() == 0
    TRex.setting("gpu_torch_device", "automatic")
    TRex.setting("gpu_torch_device_index", "-1")
    assert TRex.choose_device() == "cpu"
    TRex.setting("gpu_torch_device", "webgpu")
    try:
        TRex.choose_device()
    except RuntimeError as error:
        assert expected_error in str(error), str(error)
    else:
        raise AssertionError("Explicit WebGPU selection succeeded with no device")
finally:
    TRex.setting("gpu_torch_device", original_device)
    TRex.setting("gpu_torch_device_index", str(original_index))

print(f"TRex verified CPU selection and explicit WebGPU failure after {expected_error}", flush=True)
