"""Run TRex YOLO26 detection and segmentation on the bundled sample movie."""

from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import cv2
import numpy as np
import torch
import TRex
from _wasm_torch_runtime import http_get
from browser_packages import model_session
from trex_yolo import YOLOModel


def check_device_selection():
    original_device = TRex.setting("gpu_torch_device")
    original_index = int(TRex.setting("gpu_torch_device_index"))
    try:
        TRex.setting("gpu_torch_device", "automatic")
        assert TRex.choose_device() == "webgpu"

        TRex.setting("gpu_torch_device", "cpu")
        TRex.setting("gpu_torch_device_index", "-1")
        assert TRex.choose_device() == "cpu"

        TRex.setting("gpu_torch_device", "webgpu")
        TRex.setting("gpu_torch_device_index", "0")
        assert TRex.choose_device() == "webgpu:0"

        TRex.setting("gpu_torch_device_index", "1")
        try:
            TRex.choose_device()
        except RuntimeError as error:
            assert "Only WebGPU device index 0 is available" in str(error)
        else:
            raise AssertionError("TRex accepted WebGPU device index 1")
    finally:
        TRex.setting("gpu_torch_device", original_device)
        TRex.setting("gpu_torch_device_index", str(original_index))


def read_frames(path):
    video = cv2.VideoCapture(str(path))
    try:
        frames = []
        for _ in range(3):
            ok, frame = video.read()
            assert ok, f"Could not decode a frame from {path.name}"
            frames.append(frame)
        return frames
    finally:
        video.release()


def predict(path, frames, device):
    TRex.setting("gpu_torch_device", device)
    config = TRex.ModelConfig(TRex.ModelTaskType.detect, False, str(path))
    model = YOLOModel(config)
    model.load()
    assert model.device.type == device
    scales = [np.ones(2, dtype=np.float32)] * len(frames)
    offsets = [np.zeros(2, dtype=np.float32)] * len(frames)

    start = perf_counter()
    model.predict(frames, scales, offsets, conf=0.25, verbose=False)
    cold = perf_counter() - start
    start = perf_counter()
    results = model.predict(frames, scales, offsets, conf=0.25, verbose=False)
    warm = perf_counter() - start
    print(f"TRex YOLO {path.name} on {device}: cold {cold:.3f}s, warm {warm:.3f}s for {len(frames)} frames", flush=True)
    return results


def check_model(path, frames, segmentation):
    dispatches_before = torch.webgpu.runtime_stats()["dispatches"]
    gpu_results = predict(path, frames, "webgpu")
    assert torch.webgpu.runtime_stats()["dispatches"] > dispatches_before, f"{path.name} did not dispatch any GPU kernels"
    cpu_results = predict(path, frames, "cpu")
    found = False
    for cpu, gpu in zip(cpu_results, gpu_results, strict=True):
        if cpu.boxes is None or not len(cpu.boxes):
            continue
        assert gpu.boxes is not None and len(gpu.boxes), f"{path.name} returned no WebGPU detections"
        cpu_index = int(np.argmax(cpu.boxes[:, 4]))
        gpu_index = int(np.argmax(gpu.boxes[:, 4]))
        np.testing.assert_allclose(gpu.boxes[gpu_index, :4], cpu.boxes[cpu_index, :4], rtol=0.02, atol=2)
        np.testing.assert_allclose(gpu.boxes[gpu_index, 4], cpu.boxes[cpu_index, 4], rtol=0, atol=0.03)
        assert gpu.boxes[gpu_index, 5] == cpu.boxes[cpu_index, 5]
        if segmentation:
            assert len(gpu.masks) == len(gpu.boxes) and np.count_nonzero(gpu.masks[gpu_index]) > 0
        found = True
    assert found, f"{path.name} produced no detections on the sample frames"


check_device_selection()

original_device = TRex.setting("gpu_torch_device")
original_index = int(TRex.setting("gpu_torch_device_index"))
try:
    TRex.setting("gpu_torch_device_index", "-1")
    with TemporaryDirectory() as directory, model_session() as session:
        root = Path(directory)
        movie = root / "clip-0000.mp4"
        status, data = http_get("assets/videos/clip-0000.mp4")
        assert status == 200, f"Could not fetch the sample movie (HTTP {status})"
        movie.write_bytes(data)
        frames = read_frames(movie)
        for filename, segmentation in (("yolo26n.pt", False), ("yolo26n-seg.pt", True)):
            model_path = root / filename
            response = session.get(f"https://github.com/ultralytics/assets/releases/download/v8.4.0/{filename}")
            response.raise_for_status()
            model_path.write_bytes(response.content)
            check_model(model_path, frames, segmentation)
finally:
    TRex.setting("gpu_torch_device", original_device)
    TRex.setting("gpu_torch_device_index", str(original_index))

print(f"TRex WebGPU YOLO detection and segmentation passed; CPU fallbacks {torch.webgpu.fallback_stats()}", flush=True)
