"""Exercise the V200 identity training and checkpoint paths in browser TRex."""

import math
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import torch
import TRex
import visual_recognition_torch as recognition


class TrainingResults:
    stop_training = False

    def __init__(self):
        self.batch_losses = []
        self.validation_losses = []
        self.batch_times = []
        self.last_batch = None

    def on_batch_end(self, batch, logs):
        now = perf_counter()
        self.batch_times.append(now - self.last_batch)
        self.last_batch = now
        self.batch_losses.append(logs["loss"])

    def on_epoch_end(self, epoch, logs):
        self.validation_losses.append(logs["val_loss"])


def check_identity(directory, benchmark_device):
    torch.manual_seed(321)
    inputs = (80, 80, 1, [0, 1])
    (recognition.image_width, recognition.image_height,
     recognition.image_channels, recognition.classes) = inputs
    recognition.network_version = "v200"
    recognition.get_abort_training = lambda: False

    device = TRex.choose_device()
    assert device == benchmark_device
    model = recognition.get_default_network(inputs=inputs)
    original_parameter = next(model.parameters()).detach().cpu().clone()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer)
    criterion = torch.nn.CrossEntropyLoss()
    callback = TrainingResults()
    frames = torch.rand((2, 80, 80, 1)).mul_(255)
    labels = torch.tensor([0, 1])
    validation_frames = frames.flip(2)
    crops = validation_frames.numpy()
    settings = {"image_width": 80, "image_height": 80, "image_channels": 1,
                "classes": [0, 1], "epochs": 1}

    uses_webgpu = device.startswith("webgpu")
    before = torch.webgpu.runtime_stats()["dispatches"] if uses_webgpu else 0
    inference_times = []
    for _ in range(3):
        start = perf_counter()
        recognition.predict_numpy(model, crops, batch_size=2, device=device)
        inference_times.append(perf_counter() - start)

    callback.last_batch = perf_counter()
    recognition.train(model, [(frames, labels), (validation_frames, labels)], [(validation_frames, labels)],
                      criterion, optimizer, callback, scheduler, settings, device)
    assert len(callback.batch_losses) == 2 and all(map(math.isfinite, callback.batch_losses))
    assert len(callback.validation_losses) == 1 and math.isfinite(callback.validation_losses[0])
    assert not torch.equal(next(model.parameters()).detach().cpu(), original_parameter)
    if uses_webgpu:
        assert torch.webgpu.runtime_stats()["dispatches"] > before
        print(f"TRex V200 WebGPU runtime {torch.webgpu.runtime_stats()}", flush=True)
        print(f"TRex V200 WebGPU memory {torch.webgpu.memory_stats()}", flush=True)
    print(f"TRex V200 on {device}: inference seconds {inference_times}; training step seconds {callback.batch_times}",
          flush=True)

    history_path = Path(directory) / "training_history.npz"
    samples = {identity: 1 for identity in np.arange(2)}
    np.savez(history_path, samples_per_class=np.array(samples, dtype=object))
    with np.load(history_path, allow_pickle=True) as history:
        assert history["samples_per_class"].item() == {0: 1, 1: 1}

    expected = recognition.predict_numpy(model, crops, batch_size=2, device=device)
    assert expected.shape == (2, 2)
    np.testing.assert_allclose(expected.sum(axis=1), [1, 1], rtol=1e-4, atol=1e-4)

    output = str(Path(directory) / "v200")
    recognition.save_model_files(model, output, accuracy=0.0, epoch=0)
    del optimizer, scheduler, model
    for _ in range(2):
        restored, _ = recognition.load_model_from_file(output + "_dict.pth", device, inputs=inputs)
        prediction = recognition.predict_numpy(restored, crops, batch_size=2, device=device)
        np.testing.assert_allclose(prediction, expected, rtol=1e-4, atol=1e-4)
        del restored

    graph, _ = recognition.load_model_from_file(output + "_model.pt2", device, inputs=inputs)
    graph_prediction = recognition.predict_numpy(graph, crops, batch_size=2, device=device)
    np.testing.assert_allclose(graph_prediction, expected, rtol=1e-4, atol=1e-4)


original_device = TRex.setting("gpu_torch_device")
original_index = int(TRex.setting("gpu_torch_device_index"))
benchmark_device = globals().get("BENCHMARK_DEVICE", "webgpu:0")
try:
    TRex.setting("gpu_torch_device", benchmark_device.split(":")[0])
    TRex.setting("gpu_torch_device_index", "-1" if benchmark_device == "cpu" else "0")
    with TemporaryDirectory() as output_directory:
        check_identity(output_directory, benchmark_device)
finally:
    TRex.setting("gpu_torch_device", original_device)
    TRex.setting("gpu_torch_device_index", str(original_index))

if benchmark_device.startswith("webgpu"):
    print(f"TRex WebGPU V200 CPU fallbacks {torch.webgpu.fallback_stats()}", flush=True)
print(f"TRex V200 identity test passed on {benchmark_device}", flush=True)
