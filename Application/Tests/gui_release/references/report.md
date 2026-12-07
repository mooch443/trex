# TRex GUI release run

- Run ID / UTC start and finish:
- Requested scope (all cases or named subset):
- Overall result: NOT_RUN
- Executable path (including resolved symlink/bundle executable):
- Executable SHA-256:
- Reported version / build configuration:
- Build revision supplied by user (unknown if unavailable):
- Conda environment / prefix / package inventory artifact:
- OS / architecture / display scale / window size:
- Resource root / layout and default-settings hashes:
- Suite revision or file hashes (separate from binary revision):
- Exact launch command, working directory, and environment overrides:
- Process/session/window identity:
- Startup overrides and reason for each:
- Fixture originals, copied paths, SHA-256 values, and settings edits:
- Additional model / partial-PV / hole fixture provenance:
- App log path / final exit status:
- Evidence limitations:

## Product findings before release

List each reproduced product problem, its impact, and the result that would
verify a fix. For each one, include:

- Case ID, build, environment, launch command, input and settings.
- Ordered actions from launch to the failure, including relevant timing.
- Expected and observed results and whether the failure reproduced.
- Screenshot, log excerpt, crash stack if available, and exact artifacts.

## Results

Use PASS, FAIL, BLOCKED, or NOT_RUN. Retain every row, including omitted cases.
List subcase results explicitly when they differ. Overall PASS requires all
cases and subcases to pass; report failures and incomplete coverage separately.

| ID | Case | Status | Evidence / observed values / blocker |
| --- | --- | --- | --- |
| GUI-01 | Startup | NOT_RUN | |
| GUI-02 | Fresh conversion and tracking | NOT_RUN | |
| GUI-02 | Empty annotation marker | NOT_RUN | Record the annotated and observation frames and the three timeline captures. |
| GUI-02 | Pose creation | NOT_RUN | Record the modifier and whether the pending points and **Annotate guppy** appeared. |
| GUI-02 | Pose zoom, point menu, and removal | NOT_RUN | Record how the pose was created or prepared, the frame, and the selected point's visibility before and after. |
| GUI-02 | Box annotation | NOT_RUN | Record drag, zoom, corner menu, and label removal. |
| GUI-03 | Cancel reconversion twice | NOT_RUN | |
| GUI-04 | Start over | NOT_RUN | |
| GUI-05 | Stop and Continue | NOT_RUN | Record PV lengths and saved tracking ranges before and after Continue. |
| GUI-06 | Paths, saved state, and configuration | NOT_RUN | |
| GUI-07 | Property editing and validation | NOT_RUN | |
| GUI-07 | Native Undo/Redo | NOT_RUN | |
| GUI-08 | Reset between files | NOT_RUN | |
| GUI-08 | Resize and restore | NOT_RUN | Record image dimensions, Parameters width, and timeline height. |
| GUI-08 | Move at restored size | NOT_RUN | Record screen origins, window size, display scale, and control dimensions. |
| GUI-09 | Outline alignment | NOT_RUN | |
| GUI-10 | Hole-outline alignment | NOT_RUN | |
| GUI-11 | Error recovery | NOT_RUN | |
| GUI-12 | Quit | NOT_RUN | |
| GUI-13a | Automatic raw-video startup without `-load` | NOT_RUN | Record both launches, the PV hash, and the reopened frame. |
| GUI-13b | Automatic raw-video startup with `-load` | NOT_RUN | Record both launches, the PV hash, and the restored saved frame. |
| GUI-14 | PV and results paths after changing the prefix | NOT_RUN | Record displayed paths, restored frames, and the corrupt-file error. |

## Action trace

For each case, record its starting state, exact actions and entered values,
dialog choices, relevant frame/object IDs, elapsed waits, observed results, and
screenshot/log paths. Preserve the first failed attempt alongside any retries.

## Artifacts and coverage gaps

List created PV/settings/results/export files and evidence paths. Explain every
blocked/unrun subcase and any difference from the prepared fixture recipe.
For settings Undo and Redo, record the window readbacks, any Save State
prompt, and the results of the GUI-07 compiled fallback. Identify which
behavior each result exercised. Record transient preview glitches separately
from failures in the saved data or completed tracking.
If compiled tests ran, include the conversion round trip's result and which
output layouts exercised suppression.
Record the final process state. Keep the artifacts for reruns and comparison.
