# Visual identification checkpoint review

Use a copied PV with existing tracks, and edit `visual_identification_model_path`
in **Parameters**. Verify the committed path before opening **Menu → Train visual
identification (VI)**. Use models with the same class and channel counts as the
recording, except for the incompatible fixture below.

| Case | Action | Expected result |
| --- | --- | --- |
| Modern checkpoint and cancellation | Open **Load VI** with a modern export that differs in dimensions, architecture, scale, and both tracking settings. Cancel the review. | Required dimensions and architecture show both values. Null scale reads “resize to fill”. Tracking choices start unchecked. The previous crop settings, tracks, and active model survive cancellation. |
| Modern checkpoint and retrack | Reopen the review. First leave both tracking settings unchecked and apply. Reopen with the tracking settings still different and select both. | The first load preserves tracks. Selecting either changes **Apply** to **Apply and retrack**. Selecting both starts a single reanalysis from frame zero. |
| Disk-based Apply VI | With no active model, open **Apply VI** for a disk checkpoint and select a tracking setting. | The review appears before prediction. Prediction starts once initial reanalysis finishes. Observe any subsequent automatic identity correction separately. |
| Legacy dictionary and TorchScript | Repeat with a weights dictionary and a TorchScript archive that each contain only crop and architecture metadata among the six reviewed settings. Accept the first review and load the second at the matching resolution and architecture. | The first review lists only dimensions and architecture. The matching archive loads directly. The terminal identifies both formats and the chosen paths. |
| Channel mismatch | Set the path to a checkpoint with the same class count and a different channel count, then request loading. | The VI dialog describes the dimension mismatch. The terminal shows the rejected candidate and the Python traceback. The active model and tracks survive the failure. |
| Uniqueness | Enable **Display → Uniqueness (VI)** and replace a loaded model. Change the crop scale after the new model is loaded. | The curve refreshes using the new checkpoint and refreshes again after the crop change. |
| Uniqueness after retracking | With a model loaded and **Display → Uniqueness (VI)** showing a curve, reanalyse all frames and leave the display enabled. | The old curve clears. After tracking completes, the curve is recalculated and spans the new tracked range without toggling the display. |
| Training output | Run short VI training on the copied recording. | The terminal shows plain epoch status followed by validation metrics. The progress panel retains styling. Progress models are removed once final weights are committed. |
