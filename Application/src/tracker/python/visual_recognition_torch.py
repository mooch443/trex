"""Visual recognition training/inference utilities for TRex.

This module provides:
- Dataset/wrapper utilities that operate on NHWC images in [0,255]
- Thread-backed prefetching for DataLoader iteration
- Training loop with AMP, validation callback, and early stopping via a
  project-specific "uniqueness" metric
- Checkpoint save/load helpers supporting state_dict, torch.export and legacy TorchScript

External callers generally pass images as NumPy arrays (HxWxC), while models
internally consume NCHW tensors via a wrapper defined in
`visual_identification_network_torch`.
"""

# Standard library imports
import gc
import torch
import json
import os
import tempfile
import threading
import traceback
from queue import Queue

# Third-party imports
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from typing import Optional

from trex_utils import UserCancelException, UserSkipException, resolve_model_name, save_pytorch_model_as_export

# Local imports
import os
try:
    import TRex  # embedded module from the host app
except Exception:
    # Worker processes (spawn) can’t see the embedded module. Use a stub.
    class _TRexStub:
        @staticmethod
        def log(*args, **kwargs): pass  # or print("[TRex]", *args)
        @staticmethod
        def warn(*args, **kwargs): pass
        @staticmethod
        def choose_device(): return os.environ.get("TREX_DEFAULT_DEVICE", "cpu")
        @staticmethod
        def setting(_name, _default=None): return _default
        @staticmethod
        def tqdm(*args, **kwargs):
            from tqdm import tqdm as _tqdm
            return _tqdm(*args, **kwargs)
    TRex = _TRexStub()

import trex_utils
from trex_utils import _first_shape, _as_batched_np, load_checkpoint_from_file, check_checkpoint_compatibility, ConfigurationError

static_inputs : torch.Tensor = None
static_targets : torch.Tensor = None
loaded_checkpoint : dict = None
loaded_weights : TRex.VIWeights = None
p_softmax = None
output_path : Optional[str] = None
X : Optional[list[np.ndarray]] = None
Y : Optional[list[int]] = None
X_val : Optional[list[np.ndarray]] = None
Y_val : Optional[list[int]] = None

def _dbg_enabled() -> bool:
    """Return True if verbose debug logging is enabled via TREX_DEBUG_TRAIN=1."""
    return os.environ.get("TREX_DEBUG_TRAIN", "0") == "1"

def _dbg_tensor(name: str, t: torch.Tensor | None):
    """Log basic properties of a tensor when debug is enabled."""
    if not _dbg_enabled() or t is None:
        return
    try:
        TRex.log(f"[DBG] {name}: shape={tuple(t.shape)} dtype={t.dtype} device={t.device} contiguous={t.is_contiguous()} stride={t.stride()} req_grad={t.requires_grad}")
    except Exception as e:
        TRex.warn(f"[DBG] failed to inspect {name}: {e}")

def _dbg_model(name: str, model: nn.Module | None):
    """Log model name, parameter counts, and device when debug is enabled."""
    if not _dbg_enabled() or model is None:
        return
    try:
        num_params = sum(p.numel() for p in model.parameters())
        num_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        model_device = str(next(model.parameters()).device) if any(True for _ in model.parameters()) else "cpu"
        TRex.log(f"[DBG] {name}: {model.__class__.__name__} with {num_params} params ({num_trainable} trainable) on {model_device}")
    except Exception as e:
        TRex.warn(f"[DBG] failed to inspect {name}: {e}")

def save_model_files(model, output_path, accuracy, suffix='', epoch=None, training_settings=None):
    """Persist the model in two forms and attach training metadata.

    - Writes `<output_path><suffix>_dict.pth`: Python checkpoint with `state_dict` and `metadata`.
    - Writes `<output_path><suffix>_model.pt2`: inference graph via `torch.export`.

    Metadata includes input_shape (W,H,C), num_classes, video_name, epoch,
    uniqueness (float), and model_type.
    """
    checkpoint = {
        'model': None,
        'state_dict': None,
        'metadata': {
            **(training_settings or {}),
            'input_shape': (image_width, image_height, image_channels),
            'num_classes': len(classes),
            'video_name': TRex.setting("source"),
            'epoch': epoch,
            'uniqueness': accuracy,
            'model_type': resolve_model_name(str(network_version)),
        }
    }
    with tempfile.TemporaryDirectory(dir=os.path.dirname(output_path) or ".") as directory:
        checkpoint_path = os.path.join(directory, "weights.pth")
        export_path = os.path.join(directory, "model.pt2")
        TRex.log(f"# [saving] saving model state dict to {output_path+suffix}_dict.pth")
        checkpoint['state_dict'] = model.state_dict()
        torch.save(checkpoint, checkpoint_path)

        TRex.log(f"# [saving] saving complete model to {output_path+suffix}_model.pt2")
        try:
            save_pytorch_model_as_export(model, export_path, checkpoint['metadata'])
        except Exception as e:
            TRex.warn("Error saving complete model: " + str(e))
            export_path = None

        # No older graph may take precedence over the newly saved weights.
        for model_suffix in ("_model.pt2", "_model.pth"):
            try:
                os.remove(output_path + suffix + model_suffix)
            except FileNotFoundError:
                pass
        os.replace(checkpoint_path, output_path + suffix + "_dict.pth")
        if export_path is not None:
            os.replace(export_path, output_path + suffix + "_model.pt2")
        
    TRex.log("# [saving] saved states to "+output_path+suffix+" with accuracy of "+str(accuracy))

# alternative for onehotencoder from sklearn:
class OneHotEncoder:
    """Minimal OneHotEncoder replacement for integer labels (no sklearn dependency)."""
    def __init__(self, sparse_output = False):
        self.categories_ = None

    def fit(self, y):
        """Discover sorted unique categories from `y` and return self."""
        self.categories_ = np.unique(y).tolist()
        return self

    def transform(self, y : np.ndarray):
        """Convert labels in `y` to a dense one-hot ndarray using discovered categories."""
        if self.categories_ is None:
            raise RuntimeError("You must fit the encoder before transforming data.")

        num_classes = len(self.categories_)
        one_hot = np.zeros((len(y), num_classes))
        for i, c in enumerate(y):
            one_hot[i, self.categories_.index(c)] = 1
        return one_hot

    def fit_transform(self, y : np.ndarray):
        """Fit on `y` then return its one-hot encoding."""
        return self.fit(y).transform(y)

class TRexImageDataset(Dataset):
    """Torch Dataset that yields NHWC float32 images in [0,255] and int64 labels.

    - Accepts X as np.ndarray (N,H,W,C) or list of HxWxC ndarrays
    - Applies transforms on CHW float in [0,1], then converts back to NHWC [0,255]
    """
    def __init__(self, X, Y, transform: "transforms.Compose | None" = None, device = None):
        self.X = X
        self.Y = Y if isinstance(Y, np.ndarray) else np.asarray(Y, dtype=np.int64)
        self.transform = transform
        self.device = device

    def __len__(self):
        """Return N derived from `X` (len(X) for sequences; X.shape[0] for ndarrays)."""
        return len(self.X) if not isinstance(self.X, np.ndarray) else self.X.shape[0]

    def __getitem__(self, idx):
        """Return a tuple `(x, y)` where:
        - `x` is an NHWC float32 tensor in [0,255] (transforms applied on CHW [0,1])
        - `y` is an int class index
        """
        if isinstance(self.X, np.ndarray):
            im = self.X[idx]
        else:
            im = self.X[idx]
        # im: HWC uint8/float; convert to CHW float in [0,1] for transforms
        x = torch.from_numpy(im).to(dtype=torch.float32)
        x = x.permute(2, 0, 1).contiguous().clone()  # CHW contiguous
        x = x.div(255.0)
        if self.transform is not None:
            x = self.transform(x)
        # Convert back to NHWC in [0,255] to preserve existing model path
        x = (x.clamp(0.0, 1.0) * 255.0).permute(1, 2, 0).contiguous().clone()  # HWC contiguous
        #TRex.log(f"Dataset idx {idx}: transformed image shape {self.Y.shape} dtype {self.Y.dtype} device {self.Y.device if isinstance(self.Y, torch.Tensor) else 'cpu'}")
        y = int(self.Y[idx])
        # Return a Tensor (not NumPy) to keep strides and contiguity under control
        return x, y

# --- ThreadedLoader: thread-backed prefetcher for any iterable loader ---
class ThreadedLoader:
    """A light-weight, thread-backed prefetcher for any Python iterable loader.

    Purpose:
      - Avoids multiprocessing (safe with embedded/pybind11 modules)
      - Overlaps data preparation with GPU compute via a background thread
      - Preserves the original loader's batching/collation

    Usage:
      wrapped = ThreadedLoader(train_loader, max_prefetch=2)
      for batch in wrapped: ...
    """
    def __init__(self, loader, max_prefetch: int = 2):
        self.loader = loader
        self.max_prefetch = max(1, int(max_prefetch))
        self._queue: Queue | None = None
        self._thread: threading.Thread | None = None
        self._sentinel = object()
        self._exc: BaseException | None = None

    def __len__(self):
        return len(self.loader)

    def _producer(self, it):
        try:
            for item in it:
                self._queue.put(item)
            # normal end
            self._queue.put(self._sentinel)
        except BaseException as e:
            # store exception and signal end; will be re-raised on consumer side
            self._exc = e
            self._queue.put(self._sentinel)

    def __iter__(self):
        it = iter(self.loader)
        self._queue = Queue(self.max_prefetch)
        self._exc = None
        self._thread = threading.Thread(target=self._producer, args=(it,), daemon=True)
        self._thread.start()
        return self

    def __next__(self):
        item = self._queue.get()
        if item is self._sentinel:
            # join the thread quickly and propagate producer error if any
            t = self._thread
            self._thread = None
            if t is not None and t.is_alive():
                t.join(timeout=0.1)
            if self._exc is not None:
                e = self._exc
                self._exc = None
                raise e
            raise StopIteration
        return item

def clear_caches():
    """Free device-specific caches (CUDA/MPS) and run Python GC."""
    device = TRex.choose_device()
    TRex.log(f"Clearing caches for {device}...")
    #if device == 'cuda':
    #    TRex.log(f"Before clearing: {torch.cuda.memory_summary()}")
    #elif device == 'mps':
    #    TRex.log(f"Before: {X} {Y} {X_val} {Y_val} {model}")

    if device == 'cuda':
        torch.cuda.empty_cache()
    elif device == 'mps':
        current_mem=torch.mps.current_allocated_memory()
        torch.mps.empty_cache()
        TRex.log(f"Current memory: {current_mem/1024/1024}MB -> {torch.mps.current_allocated_memory()/1024/1024}MB")
    else:
        TRex.log(f"No cache to clear {device}")

    gc.collect()

def check_device_equivalence(device, model):
    """Ensure `model` parameters live on the same device string as `device`.

    Normalizes optional `:idx` suffix differences before comparing.
    """
    model_device = str(next(model.parameters()).device)
    if model_device != device:
        # check if one of them has a : specifier and the other not
        # if yes, attach :0 to the other
        if ":" in model_device and ":" not in device:
            device += ":0"
        elif ":" in device and ":" not in model_device:
            model_device += ":0"
        if model_device != device:
            raise RuntimeError(f"Model device {model_device} and input device {device} are not the same")

def predict_numpy(model, images, batch_size, device):
    """Run batched inference and return class probabilities as np.ndarray (N,C).

    - Accepts list/array of NHWC images in [0,255]; validates against configured W,H,C.
    - Ensures model/device match; uses model's terminal Softmax if present,
      otherwise applies a cached `nn.Softmax(dim=1)` to logits.
    """
    global p_softmax

    assert device is not None, "No device provided"
    assert model is not None, "No model provided"
    assert images is not None, "No images provided"
    assert batch_size > 0, "Invalid batch size"

    N = len(images)
    assert N > 0, "No images provided"

    H, W, C = _first_shape(images)
    assert H == image_height, f"Invalid image height: {H} vs. {image_height}"
    assert W == image_width,  f"Invalid image width: {W} vs. {image_width}"
    assert C == image_channels, f"Invalid image channels: {C} vs. {image_channels}"

    # check if the model is also on the same device
    check_device_equivalence(device, model)

    model.eval()

    # predict in batches
    output = []
    with torch.no_grad():
        has_softmax = False
        try:
            #print(f"Model: {model}")
            #print(f"Model children: {list(model.named_children())[-1]}")
            has_softmax = list(model.named_children())[-1][-1].original_name == "Softmax"
        except:
            pass
        #print(f"Model has softmax: {has_softmax}")

        if p_softmax is None:
            p_softmax = nn.Softmax(dim=1).to(device)
        for i in range(0, len(images), batch_size):
            j = min(i + batch_size, N)

            #x = torch.tensor(images[i:i+batch_size], dtype=torch.float32, requires_grad=False, device=device)
            batch_np = _as_batched_np(images, slice(i, j))   # ndarray (B,H,W,C). One host copy iff list
            # Ensure float32 for MPS compatibility
            x = torch.from_numpy(batch_np).to(device, dtype=torch.float32) # Tensor (B,H,W,C)

            # check if the model ends on a softmax layer
            if has_softmax:
                output.append(model(x).cpu().numpy())
                #print("Using model's softmax")
            else:
                #TRex.log(f"Using custom softmax for {x.shape} and {x.dtype} {x.device} {device}")
                output.append(p_softmax(model(x)).cpu().numpy())
                #print("Using custom softmax")
            
            del x
        #del softmax

    #return torch.cat(output, dim=0)
    return np.concatenate(output, axis=0)


class ValidationCallback:
    """Validation and early-stopping orchestrator using per-class accuracy and a 'uniqueness' score.

    - Evaluates X_test/Y_test (one-hot) grouped by class; records worst/mean accuracy history.
    - Saves interim weights when uniqueness improves and exposes a stop flag.
    - Stops when uniqueness passes acceptance thresholds, worst-class accuracy
      saturates, or loss trends indicate overfitting (relative to `patience` and `compare_acc`).
    """
    def __init__(self, model : nn.Module, classes : list, X_test : np.ndarray, Y_test : np.ndarray, epochs : int, filename : str, prefix : str, output_path : str, compare_acc : float, settings : object, device : str):
        self.classes = classes
        self.model = model
        self.prefix = prefix
        self.output_path = output_path
        self.compare_acc = compare_acc
        self.device = device
        
        X = []
        Y = []
        if len(X_test) > 0:
            #TRex.log(f"Y_test shape: {Y_test.shape} dtype: {Y_test.dtype} device: {Y_test.device if isinstance(Y_test, torch.Tensor) else 'cpu'}")
            labels = Y_test.argmax(axis=1) if len(Y_test) > 0 else np.zeros((0,), dtype=np.int64)
            for c in classes:
                mask = (labels == c)
                if isinstance(X_test, np.ndarray):
                    a = X_test[mask]
                else:
                    idxs = np.nonzero(mask)[0]
                    a = [X_test[k] for k in idxs]
                X.append(a)
                Y.append(Y_test[mask])
        
        self.X_test : list[np.ndarray] = X
        self.Y_test : list[torch.Tensor] = Y
        self.epoch = 0
        self.batches = 0
        self.minimal_loss_allowed = 1
        self.uniquenesses = []
        self.worst_values = []
        self.mean_values = []
        self.better_values = []
        self.much_better_values = []
        self.per_class_accuracy = {}
        self.losses = []
        self.loss_diffs = []
        self.epochs = epochs
        self.best_result = {"weights":{}, "unique":-1}
        self.filename = filename
        self.settings = settings
        self.last_skip_step = np.inf
        self.stop_training = False
        
    def plot_comparison_raw(self):
        classes = self.classes

        result = np.zeros((len(classes), 4), dtype=float)
        
        self.model.eval()

        # compute a matrix with the median class, the standard deviation of the distance from Y to the correct 1-hot vector, the median sum of all classes and the accuracy
        for i, c, images, should in zip(np.arange(len(classes)), classes, self.X_test, self.Y_test):
            if len(images) == 0:
                continue

            # predict in batches
            with torch.no_grad():
                #should = should.cpu().numpy()#clone().detach().type(torch.float32).to(self.device)
                y = predict_numpy(self.model, images, self.settings["batch_size"], device=self.device)#.cpu()
            #TRex.log(f"Class {c} - {len(images)} images: {y.shape} - {should.shape} {y.dtype} {should.dtype}")
            
            #TRex.log(f"Class {c} - {len(images)} images: {y.shape} - {should.shape} {y.dtype} {should.dtype}")
            #TRex.log(f"Y: {y} - should: {should}")
            #TRex.log(f"{y - should}")

            # shape of y: (N, num_classes)
            #TRex.log(f"y.shape = {y.shape}, should.shape = {should.shape}")
            #distance : torch.Tensor = torch.abs(y - should).sum(dim=1)
            distance : np.ndarray = np.abs(y - should).sum(axis=1)
            #TRex.log(f"Distance: {distance}")
            #TRex.log(f"Values: {np.abs(y - should)}")

            # calculate the median class
            #result[i, 0] = torch.median(y.argmax(dim=1)).item()
            result[i, 0] = np.median(y.argmax(axis=1))

            # calculate the standard deviation of the distance to the correct class
            #result[i, 1] = distance.std().item()
            result[i, 1] = distance.std()

            # calculate the median sum of all classes
            #result[i, 2] = torch.sum(y, dim=1).median().item()
            result[i, 2] = np.median(np.sum(y, axis=1))

            # calculate the accuracy of the class
            #result[i, 3] = (y.argmax(dim=1) == i).float().sum().item() / len(y)
            result[i, 3] = (y.argmax(axis=1) == i).sum() / len(y)

            #result[i, 0] = np.median(np.argmin(distance, axis=1))
            #result[i, 1] = np.std(np.min(distance, axis=1))
            #result[i, 2] = np.median(np.sum(Y, axis=1))
            #result[i, 3] = np.mean(np.argmax(Y, axis=1) == np.argmax(should, axis=1))

            del images
            del should
            del y
        
        return result
    
    def update_status(self, print_out=False, logs={}, patience=5):
        """Format and push an epoch status line (best/prev. uniqueness and coarse loss change) to the TRex UI."""
        global update_work_description

        description = f"Epoch <c><nr>{min(self.epoch+1, self.epochs)}</nr></c>/<c><nr>{self.epochs}</nr></c>"
        #if len(self.X_test) > 0 and len(self.worst_values) > 0:
        #    description += f" -- worst acc/class: <c><nr>{(self.worst_values[-1]*100):.1f}</nr></c><i>%</i>"
        description += " --"

        if self.best_result["unique"] > -1:
            if self.compare_acc <= 0 or self.best_result["unique"] >= self.compare_acc:
                description += f" best uniqueness: <c><nr>{(self.best_result['unique']*100):.2f}</nr></c><i>%</i>"
                if self.compare_acc > 0:
                    description += f" <gray>(<lightgray>prev.: <c><nr>{(self.compare_acc*100):.2f}</nr></c><i>%</i></lightgray>)</gray>"
            else:
                description += f" <gray>best uniqueness: <c><nr>{(self.best_result['unique']*100):.2f}</nr></c><i>%</i></gray>"
                description += f" (<lightgray>prev.</lightgray>: <c><nr>{(self.compare_acc*100):.2f}</nr></c><i>%</i>)"
            
        elif self.compare_acc > 0:
            description += f" <lightgray>previous best uniqueness</lightgray>: <c><nr>{(self.compare_acc*100):.2f}</nr></c><i>%</i>"
        else:
            description += f" <lightgray>no recorded uniqueness</lightgray>"
        if len(self.losses) >= patience:
            description += f" <sym>△</sym>loss: <c><nr>{(abs(np.mean(self.loss_diffs[-5:])) / self.minimal_loss_allowed*100):.2f}</nr></c><i>%</i> of minimum"
        
        update_work_description(description)
        description = f"[TRAIN] {description}"

        if print_out:
            TRex.log(f"{description} {str(logs)}", strip_markup=True)

    def evaluate(self, epoch, save=True, logs={}):
        """Evaluate on the validation split, update metrics/history, and maybe save.

        Returns the current uniqueness estimate. When `save` is True, updates
        early-stopping state and may persist a progress checkpoint.
        """
        global update_work_percent, set_stop_reason, set_per_class_accuracy, set_uniqueness_history, estimate_uniqueness, acceptable_uniqueness, accepted_uniqueness

        classes = self.classes
        model = self.model
        patience = 8
        
        if update_work_percent is not None:
            update_work_percent(min(epoch + 1, self.epochs) / self.epochs)
        
        self.epoch = min(epoch + 1, self.epochs)

        if len(self.X_test) > 0:
            TRex.log(f"Comparing epoch {epoch} with {len(self.X_test)} classes")
            result = self.plot_comparison_raw()
            TRex.log(f"Result: {result[:, 3]}")

            '''import matplotlib.pyplot as plt
            plt.plot(result[:, 3])
            plt.ylim(0, 1)
            plt.ylabel('Accuracy / Class')
            plt.xlabel('Class')
            plt.show()'''
            
            for i in range(len(result[:, 3])):
                if i not in self.per_class_accuracy:
                    self.per_class_accuracy[i] = []
                self.per_class_accuracy[i].append(result[:, 3][i])
            self.mean_values.append(np.mean(result[:, 3]))
            self.worst_values.append(np.min(result[:, 3]))

            set_per_class_accuracy(result[:, 3].astype(float))
            worst_acc_per_class = np.min(result[:, 3])
        else:
            result = None
            worst_acc_per_class = -1
        
        TRex.log(f"Estimating uniqueness for epoch {epoch}...")
        unique = estimate_uniqueness()
        TRex.log(f"Uniqueness: {unique}")

        if not save:
            return unique

        self.uniquenesses.append(unique)
        set_uniqueness_history(self.uniquenesses)

        pessimism = (self.compare_acc * 0.95)**2

        if unique >= acceptable_uniqueness() and self.settings["accumulation_step"] >= -1:
            if self.settings["accumulation_step"] == -1:
                self.stop_training = True
                set_stop_reason(f"Uniqueness is sufficient ({unique:.2f})")
            elif unique >= accepted_uniqueness():
                self.stop_training = True
                set_stop_reason(f"Uniqueness is sufficient ({unique:.2f})")

        if unique > self.best_result["unique"] and (self.compare_acc <= 0 or unique >= pessimism):
            self.best_result["unique"] = unique
            self.better_values.append((epoch, unique))
            TRex.log(f"\t(saving) new best-worst-value: {unique}")
            if unique >= self.compare_acc:
                self.much_better_values.append((epoch, unique))

            global output_path
            self.best_result["weights"] = model.state_dict()
            try:
                save_model_files(model=model, output_path=output_path, accuracy=unique, suffix="_progress", epoch=epoch,
                                 training_settings=self.settings["training_settings"])
            except Exception as e:
                TRex.warn(str(e))
        else:
            TRex.log(f"\t(not saving) old best value is {self.best_result['unique']} / {unique}")

        if self.compare_acc > 0 and len(self.uniquenesses) >= patience and self.best_result["unique"] < pessimism:
            set_stop_reason(f"uniqueness stayed below {int(pessimism * 10000.0) / 100.0}% in the first epochs")
            TRex.log(f"[STOP] best result is below {pessimism} even after {epoch} epochs.")
            self.stop_training = True

        key = "val_loss" if "val_loss" in logs else "loss"
        akey = "val_acc" if "val_acc" in logs else "acc"

        assert key in logs
        current_loss = logs[key]
        previous_loss = np.finfo(float).max
        
        if len(self.losses) > 0:
            l = np.nanmean(self.losses[-patience:])
            if not np.isnan(l):
                previous_loss = l
        self.losses.append(current_loss)
        if len(self.losses) > 1:
            mu = np.mean(self.losses[-patience:-1])
            self.loss_diffs.append((current_loss - mu))

        loss_diff = max(0.00000001, previous_loss - current_loss)
        self.minimal_loss_allowed = 0.05 * 10**(int(np.log10(current_loss)) - 1)
        change = np.diff(self.losses)

        if len(self.losses) > 1:
            TRex.log(f"\tminimal_loss_allowed: {self.minimal_loss_allowed} -> mu: {mu} current diffs: {self.loss_diffs} average: {np.mean(self.loss_diffs[-patience:])}")

        if not self.stop_training:
            long_time = int(max(8, self.epochs * 0.1))
            long_time = min(long_time, 13)

            worst_value_backlog = patience
            TRex.log(f"-- worst_value (backlog={worst_value_backlog}) {self.worst_values[-worst_value_backlog:]} -- long time: {long_time}")
            if not self.stop_training and len(self.worst_values) >= worst_value_backlog and self.settings["accumulation_step"] >= -1:
                acc = np.array(self.worst_values[-worst_value_backlog:])
                if (acc > 0.97).all() or worst_acc_per_class >= 0.99:
                    TRex.log(f"[STOP] {acc} in {akey} has been > 0.97 for consecutive epochs. terminating.")

                    rounded_str = ", ".join([f'{x:.2f}' for x in acc])
                    set_stop_reason(f"{akey} good enough ({rounded_str})")
                    self.stop_training = True

            if not self.stop_training and len(self.uniquenesses) >= long_time and self.settings["accumulation_step"] > 0:
                acc = np.diff(self.uniquenesses[-long_time:]).mean()
                TRex.log(f"Uniqueness plateau check: {np.diff(self.uniquenesses[-long_time:])} -> {acc}")
                if acc <= 0.01:
                    set_stop_reason("uniqueness plateau")
                    rounded_str = ", ".join([f'{x:.2f}' for x in self.uniquenesses[-long_time:]])
                    TRex.log(f"[STOP] Uniqueness has been plateauing for several epochs. terminating: {rounded_str}")
                    self.stop_training = True

            if not self.stop_training and len(self.losses) > 1:
                if len(self.losses) >= patience and abs(np.mean(self.loss_diffs[-patience:])) < self.minimal_loss_allowed:
                    if self.settings["accumulation_step"] > 0 or (self.last_skip_step == self.settings["accumulation_step"] and len(self.uniquenesses) >= self.epochs * 0.5):
                        self.stop_training = True
                        set_stop_reason("small loss in consecutive epochs")
                        if self.settings["accumulation_step"] <= 0:
                            TRex.log(f"[STOP] Before second accumulation step, but #{len(self.uniquenesses)} epochs / {self.epochs} is more than 50%.")
                        else:
                            TRex.log(f"[STOP] Loss is very small in consecutive epochs (epoch {epoch}). stopping. loss was {current_loss} vs. {mu} {self.loss_diffs[-2:]}")
                    else:
                        TRex.log("(skipping small loss stopping criterion in first accumulation step)")
                        self.last_skip_step = self.settings["accumulation_step"]
                elif len(change) >= 2:
                    TRex.log(f"\t{current_loss} => {current_loss - mu} ({current_loss} / {mu})")
                count = 0
                for i in range(-10, -1):
                    v = change[i:i+1]
                    if len(v) > 0 and v[0] >= 0:
                        count += 1
                    elif len(v) > 0:
                        count = 0
                TRex.log(f"\tcounted {count} increases in loss in consecutive epochs - {change}")
                if count >= 4 and (self.settings["accumulation_step"] != 0 or (self.settings["accumulation_step"] == 0 and len(self.losses) >= 30)):
                    set_stop_reason("overfitting")
                    TRex.log(f"[STOP] overfitting. stopping with loss diffs: {change}")
                    self.stop_training = True

        self.update_status(True, logs=logs, patience=patience)
        self.batches = 0
        return unique
    
    def on_epoch_end(self, epoch, logs={}):
        """Hook called after each epoch to run evaluation and handle user abort/skip."""
        TRex.log(f"Epoch {epoch}/{self.epochs} ended: {logs}")
        worst_value = self.evaluate(epoch, True, logs)

        global get_abort_training, get_skip_step
        if get_abort_training():
            global UserCancelException
            self.stop_training = True
            raise UserCancelException()
        if get_skip_step():
            global UserSkipException
            self.stop_training = True
            raise UserSkipException()

    def on_batch_end(self, batch, logs={}):
        """Hook called after a training batch to update progress and check abort/skip."""
        #TRex.log(f"Batch {batch} ended")
        global get_abort_training, get_skip_step
        if get_abort_training():
            global UserCancelException
            self.stop_training = True
            raise UserCancelException()
        if get_skip_step():
            global UserSkipException
            self.stop_training = True
            raise UserSkipException()

        self.batches += 1
        if batch % 50 == 0:
            self.update_status(logs=logs)
            global update_work_percent
        epoch = self.epoch
        epoch += self.batches / self.settings["per_epoch"]
        #TRex.log(f"Epoch: {epoch}: {self.batches} / {self.settings['per_epoch']}")
        update_work_percent(epoch / self.epochs)

def network_inputs():
    return image_width, image_height, image_channels, classes


def get_default_network(*, initialize_dino=True, for_checkpoint=False, version=None, inputs=None):
    """Instantiate and return the selected model via ModelFetcher on the active device."""
    from visual_identification_network_torch import ModelFetcher

    # if no device is specified, use cuda if available, otherwise use mps/cpu
    device = TRex.choose_device()
    assert device is not None, "No device specified"

    version = version or network_version
    width, height, channels, identities = inputs or network_inputs()
    loaded_model = ModelFetcher().get_model(version, len(identities), channels, width, height,
                                           device=device, initialize_dino=initialize_dino, for_checkpoint=for_checkpoint)
    TRex.log(f"Initialized recognition network {version} with {channels} input channels.")
    TRex.log(f"Trainable parameters: {sum(p.numel() for p in loaded_model.parameters() if p.requires_grad)}")
    TRex.log(f"Device: {device}")

    return loaded_model

def reinitialize_network():
    """Reset the global `model` to a fresh architecture and clear loaded weights."""
    global model, loaded_checkpoint, loaded_weights
    model = get_default_network()
    loaded_checkpoint = None
    loaded_weights = None

def get_loaded_weights():
    """Return the serialized string representation of the currently loaded weights."""
    global loaded_weights
    return loaded_weights.to_string()


def apply_checkpoint_to_model(target_model: torch.nn.Module, checkpoint, *, strict=False, inputs=None):
    """
    Applies weights from the checkpoint to the given target_model,
    checking compatibility based on metadata if available.

    The checkpoint can be:
      - A dict with a "state_dict" field (preferred)
      - A dict with a "model" field (TorchScript or nn.Module); we will extract its state_dict

    Compatibility is verified against the current training configuration
    (image size, channels, classes) using checkpoint metadata when available.
    """
    inputs = inputs or network_inputs()
    state_dict = None
    version = network_version

    if isinstance(checkpoint, dict):
        if "metadata" in checkpoint:
            metadata = checkpoint["metadata"]
            strict = strict or bool(metadata and metadata.get("model_type") == "vit_s8_dino")
            check_checkpoint_compatibility(
                *inputs,
                metadata=metadata,
                context="target model"
            )
            saved_type = resolve_model_name(metadata.get("model_type") or None) if metadata else None
            if target_model is None and saved_type:
                version = saved_type
            elif (strict or network_version == "vit_s8_dino") and saved_type not in (None, resolve_model_name(str(network_version))):
                raise ConfigurationError(
                    f"Cannot load model {metadata['model_type']} with architecture {network_version}. "
                    "Select the matching visual_identification_version."
                )
        # Prefer an explicit state_dict over a serialized model
        if "state_dict" in checkpoint and checkpoint["state_dict"] is not None:
            TRex.log("The checkpoint has a state_dict...")
            state_dict = checkpoint["state_dict"]
        elif "model" in checkpoint and checkpoint["model"] is not None:
            TRex.log("Extracting state_dict from checkpoint model...")
            try:
                state_dict = checkpoint["model"].state_dict()
            except Exception as e:
                raise Exception("Failed to extract state dict from model in checkpoint: " + str(e))
        else:
            state_dict = checkpoint
            TRex.warn("Invalid checkpoint format: missing both 'model' and 'state_dict' keys. Assuming this is only a state_dict.")
    else:
        state_dict = checkpoint

    try:
        if target_model is None:
            target_model = get_default_network(for_checkpoint=True, version=version, inputs=inputs)
        
        # Training requires matching weights; legacy inference accepts partial state dictionaries.
        missing, unexpected = target_model.load_state_dict(state_dict, strict=strict or version == "vit_s8_dino")
        if missing or unexpected:
            TRex.warn(f"load_state_dict(strict=False): missing={missing}, unexpected={unexpected}")
        TRex.log("Checkpoint weights applied successfully to target model.")
        return target_model
    except Exception as e:
        raise Exception("Failed to load state dict into target model: " + str(e))

def load_model_from_file(file_path: str, device: str, new_model: torch.nn.Module = None, *, for_training=False, inputs=None) -> tuple[torch.nn.Module, dict]:
    """Use the saved graph for inference, or reconstruct a model for training.

    Weights-only checkpoints require the Python architecture even for inference.
    Training reconstruction failures are reported instead of returning an inference graph.

    Returns: (model, checkpoint_dict).
    """
    cp = load_checkpoint_from_file(file_path, device=device)

    metadata = (cp.get("metadata") or {}) if isinstance(cp, dict) else {}
    if inputs and "input_shape" in metadata:
        inputs = (*metadata["input_shape"][:2], *inputs[2:])
    inputs = inputs or network_inputs()
    model_type = metadata.get("model_type")
    if model_type and model_type not in TRex.visual_identification_versions:
        raise ConfigurationError(f"Unknown visual identification model_type: {model_type}.")
    type_label = f" ({model_type})" if model_type else ""

    if not for_training and isinstance(cp, dict) and cp.get("model") is not None:
        check_checkpoint_compatibility(
            *inputs,
            cp.get("metadata"), context="inference model" + type_label
        )
        TRex.log("Using saved model directly for inference.")
        return cp["model"].to(device).eval(), cp

    try:
        new_model = apply_checkpoint_to_model(new_model, cp, strict=for_training, inputs=inputs)
        return new_model, cp
    except Exception as e:
        raise RuntimeError(f"Cannot reconstruct model{type_label} from checkpoint state dict: {e}") from e

def refresh_settings(settings):
    """Update idle VI inputs and release weights incompatible with the crop or architecture."""
    global image_width, image_height, network_version
    width, height = int(settings["width"]), int(settings["height"])
    version = settings["model_version"]
    if loaded_weights is not None:
        metadata = (loaded_checkpoint or {}).get("metadata") or {}
        saved = metadata.get("input_shape") or (image_width, image_height)
        saved_version = metadata.get("model_type") or network_version
        if (tuple(saved[:2]) != (width, height)
                or resolve_model_name(saved_version) != resolve_model_name(version)):
            unload_weights()
    image_width, image_height = width, height
    network_version = version
    return loaded_weights is not None


def unload_weights():
    """Clear the current model/weights and free caches."""
    global model, loaded_checkpoint, loaded_weights

    TRex.log("Unloading model weights...")
    model = None
    loaded_checkpoint = None
    loaded_weights = None

    clear_caches()

def checkpoint_paths(path):
    """Prefer the exported graph, legacy TorchScript graph, then the weights-only checkpoint.
    An explicit *_dict.pth path also prefers its sibling graph when available.
    """
    if path.endswith("_dict.pth"):
        base = path[:-9]
        return [base + "_model.pt2", base + "_model.pth", path]
    if path.endswith((".pth", ".pt2", ".pt")):
        return [path]
    return [path + suffix for suffix in ("_model.pt2", "_model.pth", "_dict.pth", ".pth")]


def read_weights(paths, *, inputs=None):
    """Read the first usable candidate without changing the active model."""
    device = TRex.choose_device()
    first_error = None
    for path in paths:
        TRex.log(f"Checking candidate file {path}...")
        if not os.path.isfile(path):
            TRex.log(f"\t- Checkpoint file not found at {path}")
            continue
        try:
            candidate, checkpoint = load_model_from_file(path, device=device, inputs=inputs)
            weights = weights_from_checkpoint(path, checkpoint)
        except Exception as error:
            TRex.log(f"Failed to load from {path}: {error}")
            if first_error is None:
                first_error = (path, error)
            continue

        TRex.log(f"\t+ Selected checkpoint {path}")
        return candidate, checkpoint, weights

    if first_error:
        path, error = first_error
        raise RuntimeError(f"Cannot load {path}: {error}") from error
    return None


def setting_text(value):
    print("setting_text called with value:", value)
    return value if isinstance(value, str) else json.dumps(value, allow_nan=False)


def weights_from_checkpoint(path, checkpoint):
    metadata = checkpoint.get("metadata") or {}
    modified = metadata.get("modified")
    if modified is None:
        try:
            # get modified time as a unix timestamp
            modified = int(os.path.getmtime(path))
            TRex.log(f"\t+ Got modified time from file: {modified}")
        except OSError as e:
            TRex.warn(f"\t- Failed to get modified time for {path}: {str(e)}")
    shape = metadata.get("input_shape")
    training_settings = ("individual_image_size", "individual_image_scale", "individual_image_normalization", "midline_invert", "track_threshold")
    return TRex.VIWeights(
        path=path, model_type=metadata.get("model_type") or "", uniqueness=metadata.get("uniqueness"),
        status="FINISHED", modified=modified, loaded=False,
        resolution=TRex.DetectResolution(shape[:2]) if shape else None, classes=metadata.get("num_classes"),
        training_settings={key: setting_text(metadata[key]) for key in training_settings if key in metadata},
    )


def activate_weights(candidate):
    global model, loaded_checkpoint, loaded_weights, network_version
    model, loaded_checkpoint, loaded_weights = candidate
    loaded_weights.loaded = True
    metadata = loaded_checkpoint.get("metadata") or {}
    if metadata.get("model_type"):
        network_version = metadata["model_type"]
    return loaded_weights.to_string()


def load_weights(path: Optional[str] = None) -> str:
    global model, loaded_checkpoint, loaded_weights
    model = loaded_checkpoint = loaded_weights = None
    path = output_path if path is None else path
    candidate = read_weights(checkpoint_paths(path))
    if candidate is None:
        raise RuntimeError(f"No checkpoint found for {path}.")
    return activate_weights(candidate)


def model_setting_changes(current, metadata):
    """Compare only recorded settings. A missing scale and an explicitly null scale have different meanings."""
    saved = dict(metadata)
    if "input_shape" in metadata and "individual_image_size" not in saved:
        print("metadata has inut shape", metadata["input_shape"][:2])
        saved["individual_image_size"] = list([int(x) for x in metadata["input_shape"][:2]])
    version = metadata.get("model_type")
    if version and resolve_model_name(version) != resolve_model_name(current["visual_identification_version"]):
        saved["visual_identification_version"] = version

    return {key: setting_text(value) for key, value in current.items()
            if key in saved and value != saved[key]}


def review_weights(request):
    """Inspect weights at their saved resolution. On confirmation, load exactly the reviewed file."""
    global image_width, image_height, image_channels, classes
    try:
        path = request["path"]
        current = request["current"]
        expected = request.get("expected")
        width, height = map(int, current["individual_image_size"])
        inputs = width, height, int(request["channels"]), range(int(request["num_classes"]))
        paths = checkpoint_paths(path) if expected is None else [path]
        candidate = read_weights(paths, inputs=inputs)
        if candidate is None:
            if expected is None:
                return json.dumps(None)
            raise RuntimeError(f"No checkpoint found for {path}.")
        _, checkpoint, weights = candidate
        metadata = checkpoint.get("metadata") or {}
        review = {"weights": weights.to_json(), "changes": model_setting_changes(current, metadata)}
        if expected is None:
            return review
        if review != expected:
            raise ConfigurationError("The model or recording settings changed during review. Open Load VI again.")
        image_width, image_height = metadata.get("input_shape", inputs)[:2]
        image_channels, classes = inputs[2], list(inputs[3])
        return activate_weights(candidate)
    except Exception as error:
        # Keep the active Python module available when a candidate fails inspection or loading.
        traceback.print_exc()
        return json.dumps(str(error))


def find_available_weights(path: str = None) -> str:
    """Return the first usable checkpoint, or the first existing file's load error."""
    path = output_path if path is None else path
    try:
        candidate = read_weights(checkpoint_paths(path))
    except RuntimeError as error:
        traceback.print_exc()
        return json.dumps(str(error))
    return candidate[2].to_string() if candidate else json.dumps(None)

def set_weights_path(path: str):
    """Keep the loaded checkpoint's location current after its file is moved."""
    loaded_weights.path = TRex.Path(path)

def predict():
    """Predict class probabilities for global `images` and pass to `receive`.

    Validates NHWC shape against configured (W,H,C), runs `predict_numpy`, and
    emits indexes [0..N-1]. Side effect: calls `receive(output, indexes)`.
    """
    global receive, images, model, image_channels, batch_size, image_width, image_height

    device = TRex.choose_device()
    assert device is not None, "No device available for prediction."
    assert model is not None, "No model available for prediction."
    assert images is not None, "No images available for prediction."

    # Normalize to a Python list of per-image ndarrays
    #images = images if isinstance(images, list) else list(images)
    assert isinstance(images, list), "Images must be provided as a list of NumPy arrays."

    N = len(images)
    assert N > 0, "No images available for prediction."

    # Validate a representative sample (first + up to 7 more) for shape consistency
    first = images[0]
    assert isinstance(first, np.ndarray), "Each image must be a NumPy array"
    assert first.ndim == 3, f"Each image must be HxWxC, got ndim={first.ndim}"
    H, W, C = first.shape
    assert C == image_channels, f"Channel mismatch: {C} vs expected {image_channels}"
    assert (W, H) == (image_width, image_height), (
        f"Size mismatch: {(W, H)} vs expected {(image_width, image_height)}"
    )

    for k in range(1, min(8, N)):
        imk = images[k]
        if not isinstance(imk, np.ndarray) or imk.shape != (H, W, C):
            raise AssertionError(
                f"Inconsistent image at index {k}: got {None if not isinstance(imk, np.ndarray) else imk.shape}, expected {(H, W, C)}"
            )

    TRex.log(f"Predicting {N} images with shape ({N}, {H}, {W}, {C})")

    # Build indexes and run prediction; predict_numpy handles list-of-arrays by stacking per batch
    indexes = np.arange(N, dtype=np.float32)
    output = predict_numpy(model, images, batch_size, device=device).astype(np.float32, copy=False)
    TRex.log(f"Predicted images with shape {output.shape}")

    receive(output, indexes)

    # Cleanup
    del output
    del indexes
    del images
    gc.collect()

def train(model, train_loader, val_loader, criterion, optimizer : torch.optim.Adam, callback : ValidationCallback, scheduler, settings, device):
    """Mini-batch training loop with AMP and threaded prefetch.

    Consumes NHWC float inputs in [0,255] with integer labels; trains with
    CrossEntropy over logits; periodically evaluates on `val_loader`; reports
    progress via `callback` and respects its early-stopping signal.
    """
    import torchmetrics

    global get_abort_training
    num_classes = len(settings["classes"])

    # Initialize metric placeholders (precision/recall currently disabled)
    precision = torchmetrics.Precision(task='multiclass', num_classes=num_classes, average='macro').to(device)
    recall = torchmetrics.Recall(task='multiclass', num_classes=num_classes, average='macro').to(device)

    best_val_acc = 0.0
    # No softmax for training metrics; argmax on logits is identical.

    static_inputs = None
    static_targets = None
    
    # Enable kernel autotuning / TF32 where applicable
    try:
        if device == 'cuda':
            torch.backends.cudnn.benchmark = True
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
    except Exception:
        pass

    # AMP (CUDA only)
    from contextlib import nullcontext
    use_amp = (device == 'cuda' and torch.cuda.is_available())
    amp_ctx = torch.cuda.amp.autocast if use_amp else nullcontext
    try:
        # Prefer new torch.amp API where available
        scaler = torch.amp.GradScaler('cuda', enabled=use_amp)
    except Exception:
        scaler = torch.cuda.amp.GradScaler(enabled=use_amp)
    
    # Optional anomaly detection for better error traces
    if os.environ.get("TREX_TORCH_ANOMALY", "0") == "1":
        try:
            torch.autograd.set_detect_anomaly(True)
            TRex.log("[DBG] Enabled torch.autograd.set_detect_anomaly(True)")
        except Exception as e:
            TRex.warn(f"[DBG] Failed to enable anomaly detection: {e}")
    
    #import tracemalloc;
    #tracemalloc.start(50)

    for epoch in range(settings["epochs"]):
        model.train()

        running_loss = 0.0
        running_acc = 0.0
        #snapshot0 = tracemalloc.take_snapshot()
        #import torch.autograd.profiler as profiler

        #with profiler.profile(with_stack=True, profile_memory=True) as prof:
        # Wrap DataLoader with ThreadedLoader to prefetch in background
        it_loader = ThreadedLoader(train_loader, max_prefetch=int(os.environ.get("TREX_PREFETCH", "2")))
        
        for batch, (inputs, targets) in TRex.tqdm(enumerate(it_loader), total=len(it_loader)):
            #inputs = transform(inputs.permute(0, 3, 1, 2) / 255).permute(0, 2, 3, 1) * 255
            assert isinstance(inputs, torch.Tensor), f"Expected inputs to be a torch.Tensor, got {type(inputs)}"
            assert isinstance(targets, torch.Tensor), f"Expected targets to be a torch.Tensor, got {type(targets)}"
            assert inputs.ndim == 4, f"Expected inputs to be 4D (N,H,W,C), got {inputs.ndim}D"
            assert targets.ndim == 1, f"Expected targets to be 1D (N,), got {targets.ndim}D"
            assert inputs.shape[0] == targets.shape[0], f"Batch size mismatch: {inputs.shape[0]} vs {targets.shape[0]}"
            assert inputs.shape[1] == settings["image_height"] and inputs.shape[2] == settings["image_width"], f"Input size mismatch: {(inputs.shape[1], inputs.shape[2])} vs {(settings['image_height'], settings['image_width'])}"
            assert inputs.shape[3] == settings["image_channels"], f"Input channels mismatch: {inputs.shape[3]} vs {settings['image_channels']}"
            assert targets.dtype in (torch.int64, torch.int32), f"Expected targets to be integer class indices, got {targets.dtype}"
            assert targets.min() >= 0 and targets.max() < num_classes, f"Target class indices out of range: min {targets.min().item()} max {targets.max().item()} vs num_classes {num_classes}"
            
            static_inputs = inputs.to(device, non_blocking=True).contiguous()
            static_targets = targets.to(device, non_blocking=True).long().contiguous()

            '''if batch == 0 and epoch == 0:
                print(f"Batch {batch}/{len(train_loader)} - inputs: {inputs.shape} targets: {targets.shape}")

                import torchvision
                grid = torchvision.utils.make_grid(inputs.permute(0, 3, 1, 2), nrow=16, value_range=(0,255))
                image = grid.permute(1, 2, 0).cpu().numpy().astype(np.uint8)

                TRex.log(f"Image shape: {image.shape}")
                TRex.imshow("batch0", image)
                #plt.imshow(grid.permute(1, 2, 0).numpy().astype(int))
                #plt.show()'''

            if _dbg_enabled():
                _dbg_tensor("batch.inputs", static_inputs)
                _dbg_tensor("batch.targets", static_targets)

                # print model information
                _dbg_model("batch.model", model)
            
            assert static_inputs.is_contiguous()
            assert static_targets.is_contiguous()

            try:
                with amp_ctx():
                    outputs = model(static_inputs)
                    if _dbg_enabled():
                        _dbg_tensor("batch.outputs", outputs)
                    
                    loss = criterion(outputs.contiguous(), static_targets)
            except Exception as e:
                # Print diagnostics and re-raise
                _dbg_tensor("EX.inputs", static_inputs)
                TRex.warn(f"[DBG] Exception during forward/loss: {e}")
                raise

            try:
                if use_amp:
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                    optimizer.zero_grad(set_to_none=True)
                else:
                    loss.backward()
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
            except Exception as e:
                _dbg_tensor("EX.outputs", outputs)
                TRex.warn(f"[DBG] Exception during backward/step: {e}")
                raise

            with torch.no_grad():
                # Compute accuracy from logits directly (no softmax needed)
                pred = outputs.argmax(dim=1)
                acc = torch.mean((pred == static_targets).float())
            
            running_acc += acc
            running_loss += loss.item()

            logs = {'loss': loss.item(), 'acc': acc}
            callback.on_batch_end(batch, logs)

            del inputs
            del targets
            del loss
            del acc
            del logs

            #gc.collect()

        #print(prof.key_averages(group_by_stack_n=5).table(sort_by='self_cpu_time_total', row_limit=5))
        #gc.collect()

        running_loss /= len(train_loader)
        acc = running_acc / len(train_loader)

        # Set the model to evaluation mode, disabling dropout and using population
        # statistics for batch normalization.
        model.eval()

        val_loss = 0
        correct = 0
        total = 0
        if len(val_loader) > 0:
            with torch.no_grad():
                for batch, (inputs, targets) in enumerate(val_loader):
                    static_inputs = inputs.to(device).contiguous()
                    static_targets = targets.to(device).long().contiguous()

                    # Validation forward pass
                    with amp_ctx():
                        outputs = model(static_inputs)

                    loss = criterion(outputs.contiguous(), static_targets)
                    val_loss += loss.item()

                    # Calculate the accuracy using logits
                    predicted = outputs.detach().argmax(1)

                    total += static_targets.size(0)
                    correct += predicted.eq(static_targets).sum().item()

                    # Update precision and recall
                    #precision.update(predicted, static_targets.argmax(dim=1))
                    #recall.update(predicted, static_targets.argmax(dim=1))

                    del outputs
                    del loss
                    del predicted

            del static_inputs
            del static_targets

            # Compute average loss and accuracy
            val_loss /= len(val_loader)
            val_acc = correct / total
            
            # Precision/recall placeholders (computation disabled)
            val_precision = 0#precision.compute().item()
            val_recall = 0#recall.compute().item()

            # Save best model
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                #torch.save(model.state_dict(), f"{settings['output_path']}_{settings['model']}_{epoch}_{val_acc:.4f}.pth")
                #TRex.log(f"Saved best model with val_acc: {best_val_acc:.4f}")
            
            # Step the scheduler
            scheduler.step(val_loss)

            logs = {'val_loss': val_loss, 'val_acc': val_acc, 'val_precision': val_precision, 'val_recall': val_recall}
            callback.on_epoch_end(epoch, logs)

            try:
                lr = scheduler.get_last_lr()[0]
            except AttributeError:
                lr = optimizer.param_groups[0]['lr']

            TRex.log(f"Epoch {epoch}/{settings['epochs']} - loss: {running_loss} val_loss: {val_loss} - acc: {acc} val_acc: {val_acc} - precision: {val_precision} - recall: {val_recall} - LR: {lr}")

            del val_loss
            del val_acc
            del val_precision
            del val_recall
        else:
            callback.on_epoch_end(epoch, {'loss': running_loss, 'acc': acc})

            try:
                lr = scheduler.get_last_lr()[0]
            except AttributeError:
                lr = optimizer.param_groups[0]['lr']
            
            TRex.log(f"Epoch {epoch}/{settings['epochs']} - loss: {running_loss} - acc: {acc} - LR: {lr}")

        #TRex.log(f"Epoch {epoch}/{settings['epochs']}")

        if callback.stop_training:
            break
        if get_abort_training():
            TRex.log("Abort requested, stopping training...")
            break
            #raise UserCancelException()
        
        #gc.collect()
    
    del precision
    del recall

    #tracemalloc.stop()

    clear_caches()
    

def start_learning(training_settings=None):
    """Prepare datasets/loaders, configure augmentation/scheduler, and run training or evaluation.

    Uses globals (X/Y/X_val/Y_val, classes, image size, etc.), optionally saves
    training images, persists progress/history, and returns the serialized
    `loaded_weights` string. Raises if training is required but fails to improve.
    """
    global image_channels, output_prefix, filename
    global best_accuracy_worst_class, max_epochs, image_width, image_height, update_work_percent
    global output_path, classes, learning_rate, accumulation_step, global_tracklet, verbosity
    global batch_size, X_val, Y_val, X, Y, run_training, do_save_training_images, min_iterations
    global get_abort_training, model, train, network_version

    assert training_settings is None or isinstance(training_settings, dict), "training_settings must be a dict or None"

    if not run_training and loaded_weights is not None and len(X) == 0 and len(X_val) == 0:
        check_checkpoint_compatibility(image_width, image_height, image_channels, classes,
                                       (loaded_checkpoint or {}).get("metadata"), context="loaded model")
        if update_work_percent is not None:
            update_work_percent(1.0)
        X = Y = X_val = Y_val = None
        return loaded_weights.to_string()

    device = TRex.choose_device()
    assert device is not None

    if run_training and loaded_checkpoint is not None:
        try:
            model = apply_checkpoint_to_model(None, loaded_checkpoint, strict=True)
        except Exception as e:
            raise RuntimeError("Cannot continue training from this checkpoint: " + str(e)) from e

    move_range = min(0.05, 2 / min(image_width, image_height))
    TRex.log("setting move_range as " + str(move_range))
    TRex.log(f"# [run] Input data: {len(X)} training samples, {len(X_val)} validation samples.")

    abort_with_error = False

    settings = {
        "training_settings": training_settings or {},
        "epochs": max_epochs,
        "batch_size": batch_size,
        "move_range": move_range,
        "output_path": output_path,
        "image_width": image_width,
        "image_height": image_height,
        "image_channels": image_channels,
        "classes": classes,#np.array(classes, dtype=int),
        "learning_rate": learning_rate,
        "accumulation_step": accumulation_step,
        "global_tracklet": np.array(global_tracklet, dtype=int),
        "per_epoch": -1,
        "min_iterations": min_iterations,
        "verbosity": verbosity,
        #"min_acceptable_value": 0.98
    }

    # Data augmentation setup
    transform = None
    if run_training:
        from torchvision import transforms
        transform = transforms.Compose([
            #transforms.RandomRotation(degrees=5),
            transforms.RandomAffine(degrees=5, translate=(move_range, move_range)),
            transforms.ColorJitter(brightness=(0.85, 1.15),
                                    contrast=(0.85, 1.15),
                                    saturation=(0.85, 1.15),
                                    hue=(-0.05, 0.05),
                                   ),
            #transforms.RandomHorizontalFlip(),
            #transforms.RandomVerticalFlip(),
            #transforms.RandomResizedCrop((image_height, image_width), scale=(0.95, 1.05)),
        ])

    # Expect a list of per-image ndarrays (HxWxC)
    assert isinstance(X, list)
    X_train = X  # keep as sequence; batching happens per step
    Y_train = trex_utils.asarray(Y, dtype=int)

    assert isinstance(X_val, list)
    X_test = X_val
    Y_test = trex_utils.asarray(Y_val, dtype=int)

    # Keep integer class indices for training; build one-hot only for validation callback
    TRex.log(f"Y_test: {Y_test.shape}")
    onehot_encoder = OneHotEncoder(sparse_output=False)
    Y_test_one_hot = onehot_encoder.fit_transform(Y_test.reshape(-1, 1).astype(np.float32))

    def _len_images(arr):
        return len(arr) if not isinstance(arr, np.ndarray) else arr.shape[0]

    def _shape_str(arr):
        return str(arr.shape) if isinstance(arr, np.ndarray) else f"({len(arr)}, {image_height}, {image_width}, {image_channels})"

    def _min_max_median(arr):
        if isinstance(arr, np.ndarray):
            return float(arr.min()), float(arr.max()), float(np.median(arr))
        # sequence path: compute per-image extrema; approximate median from a sample
        mins = [float(im.min()) for im in arr]
        maxs = [float(im.max()) for im in arr]
        sample = arr[:min(64, len(arr))]
        med = float(np.median(np.concatenate([im.ravel() for im in sample]))) if sample else 0.0
        return float(np.min(mins)), float(np.max(maxs)), med

    # only print this if there is at least one image
    if _len_images(X_train) > 0:
        mn, mx, med = _min_max_median(X_train)
        TRex.log(f"X_train: {_shape_str(X_train)}, Y_train: {Y_train.shape} pixel min: {mn} max: {mx} median pixel: {med}")
    else:
        # generate some dummy data
        X_train = np.random.rand(1, image_height, image_width, image_channels)
        Y_train = np.random.randint(0, len(classes), size=(1,), dtype=int)
        TRex.log(f"Generated dummy data: X_train: {X_train.shape}, Y_train: {Y_train.shape} pixel min: {X_train.min()} max: {X_train.max()} median pixel: {np.median(X_train)}")

    if _len_images(X_test) > 0:
        mn, mx, med = _min_max_median(X_test)
        TRex.log(f"X_test: {_shape_str(X_test)}, Y_test: {Y_test.shape} pixel min: {mn} max: {mx} median pixel: {med}")
    else:
        X_test = np.random.rand(1, image_height, image_width, image_channels)
        Y_test = np.random.randint(0, len(classes), size=(1,), dtype=int)
        TRex.log(f"Generated dummy data: X_test: {X_test.shape}, Y_test: {Y_test.shape} pixel min: {X_test.min()} max: {X_test.max()} median pixel: {np.median(X_test)}")

    #train_data = TensorDataset(X_train, Y_train)
    #val_data = TensorDataset(X_test, Y_test)

    # Use TRexImageDataset + DataLoader (single-process) for stable threading behavior
    train_dataset = TRexImageDataset(X_train, Y_train, transform=transform, device=device)
    val_dataset = TRexImageDataset(X_test, Y_test, transform=None)

    pin_mem = (str(device) == 'cuda')
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        drop_last=False,
        num_workers=0,
        pin_memory=pin_mem
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=0,
        pin_memory=pin_mem
    )

    #train_loader = CustomDataLoader(X_train, Y_train, batch_size=batch_size, shuffle=True, transform=transform, device=device)
    #val_loader = CustomDataLoader(X_test, Y_test, batch_size=batch_size, device='cpu')

    settings["model"] = network_version
    settings["device"] = str(device)

    assert model is not None, "Model is not initialized."

    if run_training:
        criterion = nn.CrossEntropyLoss()
        if network_version == "vit_s8_dino":
            optimizer = optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=0.05)
        else:
            optimizer = optim.Adam(model.parameters(), lr=learning_rate)
        #optimizer = optim.SGD(model.parameters(), lr=0.001, momentum=0.9)

        #scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.1, verbose=True)
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.1, patience=5)

    mi = 0
    for i, c in zip(np.arange(len(classes)), classes):
        # Count max samples per class from integer labels
        mi = max(mi, int(np.sum(Y_train == c)))

    # Use DataLoader length (number of batches) for progress accounting
    per_epoch = len(train_loader)
    settings["per_epoch"] = per_epoch
    TRex.log(str(settings))

    per_class = {}
    m = 0
    cvalues = []
    for i, c in zip(np.arange(len(classes)), classes):
        # Count the number of correct samples for each class
        # and download to cpu
        #print(Y_train.argmax(dim=1).eq(c))
        #per_class[i] = Y_train.argmax(dim=1).eq(c).sum().item()
        #print(per_class[i])
        per_class[i] = int(np.sum(Y_test == c))

        cvalues.append(per_class[i])
        if per_class[i] > m:
            m = per_class[i]

    if run_training:
        # Pass one-hot labels to callback; training uses integer labels
        callback = ValidationCallback(model, classes, X_test, Y_test_one_hot, max_epochs, filename, output_prefix, output_path, best_accuracy_worst_class, settings, device)

        TRex.log(f"# [init] weights per class {per_class}")
        TRex.log(f"# [training] data shapes: train={_shape_str(X_train)} {Y_train.shape} val={_shape_str(X_test)} {Y_test.shape} classes={classes}")

        if isinstance(X_train, np.ndarray):
            min_pixel_value = float(np.min(X_train))
            max_pixel_value = float(np.max(X_train))
        else:
            min_pixel_value = float(min(im.min() for im in X_train))
            max_pixel_value = float(max(im.max() for im in X_train))

        TRex.log(f"# [values] pixel values: min={min_pixel_value} max={max_pixel_value}")
        TRex.log(f"# [values] class values: min={np.min(Y_train)} max={np.max(Y_train)}")

        if do_save_training_images():
            TRex.log(f"# [training] saving training images to {output_path}_train_images.npz")
            try:
                np.savez(output_path+"_train_images.npz",
                        X_train=(X_train if isinstance(X_train, np.ndarray) else np.stack(X_train, axis=0)),
                        Y_train=Y_train,
                        classes=classes)
            except Exception as e:
                TRex.warn("Error saving training images: " + str(e))

        # Example training call
        try:
            train(model, train_loader, val_loader, criterion, optimizer, callback, scheduler=scheduler, device=device, settings=settings)
        except UserCancelException:
            print("Training cancelled by the user.")
        except UserSkipException:
            print("Training skipped by the user.")

        if callback.best_result["unique"] != -1:
            weights = callback.best_result["weights"]
            history_path = output_path+"_"+str(accumulation_step)+"_history.npz"
            TRex.log("saving histories at '"+history_path+"'")

            # load best results from the current run
            try:
                # Prefer the weights dictionary and fall back to the legacy progress checkpoint.
                path = output_path + "_progress_dict.pth"
                try:
                    TRex.log(f"Loading weights from {path} in step {accumulation_step}")
                    model, _ = load_model_from_file(path, device=device, new_model=model, for_training=True)
                except Exception as e_load_new:
                    TRex.warn(f"Failed to load _progress_dict.pth: {e_load_new}; trying legacy _progress.pth")
                    path = output_path + "_progress.pth"
                    TRex.log(f"Loading weights from {path} in step {accumulation_step}")
                    model, _ = load_model_from_file(path, device=device, new_model=model, for_training=True)
                #apply_checkpoint_to_model(model, checkpoint)
            except Exception as e:
                TRex.warn(str(e))
                raise Exception("Failed to load weights. This is likely because either the individual_image_size is different, or because existing weights might have been generated by a different version of TRex (see visual_identification_version).")

            np.savez(history_path, #history=np.array(history.history, dtype="object"),
                     uniquenesses=callback.uniquenesses, better_values=callback.better_values, much_better_values=callback.much_better_values, worst_values=callback.worst_values, mean_values=callback.mean_values, settings=np.array(settings, dtype="object"), per_class_accuracy=np.array(callback.per_class_accuracy),
                samples_per_class=np.array(per_class, dtype="object"))
            
            try:
                #for i, layer in zip(range(len(model.layers)), model.layers):
                #    if i in weights:
                #        layer.set_weights(weights[i])

                if len(X_train) > 0:
                    callback.evaluate(max_epochs, False)
                    best_accuracy_worst_class = callback.best_result["unique"]
                    TRex.log(f"Best uniqueness of step {accumulation_step}: {best_accuracy_worst_class}")
            except:
                TRex.warn("loading weights failed")

            load_weights(output_path + "_progress")

        elif settings["accumulation_step"] == -2:
            TRex.warn("could not improve upon previous steps.")
        else:
            TRex.warn("Could not improve upon previous steps.")
            abort_with_error = True

        del callback

    else:
        # just run the test
        if update_work_percent is not None:
            update_work_percent(1.0)

        callback = ValidationCallback(model, classes, X_test, Y_test_one_hot, max_epochs, filename, output_prefix, output_path, best_accuracy_worst_class, settings, device)
        if len(X_train) > 0:
            callback.evaluate(0, False)

        del callback
    
    del X_train
    del Y_train
    del X_test
    del Y_test

    #del train_data
    #del val_data
    del train_loader
    del val_loader

    X = None
    Y = None
    X_val = None
    Y_val = None

    clear_caches()

    if abort_with_error:
        raise Exception("aborting with error")
    else:
        return loaded_weights.to_string()
