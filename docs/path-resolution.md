# TRex recording and output paths

Keep this table and the path-resolution tests up to date together whenever the rules change.
Assume TRex was launched from `/work`. An em dash means the option was omitted.
If `launch_dir()` is empty, use the process's current working directory (`cwd()`) wherever these rules refer to the launch directory.

- `-i` selects the input. Relative paths start at the launch directory.
- `-d` sets the output root. A relative `-d` starts at the launch directory. With a single file input and no `-d`, the root is the selected file's directory. For a camera, it is the launch directory.
- `-p` appends a relative subdirectory to the output root. Settings, results, exports under `data/`, and visual identification outputs under `vi/` follow this location.

| `-i` | `-p` | `-d` | Expected outcome |
|---|---|---|---|
| `clip.pv` | — | — | Open `/work/clip.pv`. Outputs in `/work/`. |
| `clip.pv` | `run` | — | Open `/work/clip.pv`. Outputs in `/work/run/`. |
| `rel/clip.pv` | `run` | — | Open `/work/rel/clip.pv`. Outputs in `/work/rel/run/`. |
| `/media/clip.pv` | `run` | — | Open `/media/clip.pv`. Outputs in `/media/run/`. |
| `/media/clip.pv` | — | `out` | Open `/media/clip.pv`. Outputs in `/work/out/`. |
| `/media/clip.pv` | `run` | `out` | Open `/media/clip.pv`. Outputs in `/work/out/run/`. |
| `rel/clip.pv` | `run` | `/exports` | Open `/work/rel/clip.pv`. Outputs in `/exports/run/`. |
| `clip.mov` | — | — | Use or create `/work/clip.pv`. Other outputs alongside it. |
| `clip.mov` | `run` | — | Use or create `/work/run/clip.pv`. Other outputs alongside it. |
| `run/clip.mov` | `run` | — | Use or create `/work/run/run/clip.pv`. Other outputs alongside it. |
| `rel/clip.mov` | `run` | — | Use or create `/work/rel/run/clip.pv`. Other outputs alongside it. |
| `/media/clip.mov` | `run` | — | Use or create `/media/run/clip.pv`. Other outputs alongside it. |
| `/media/clip.mov` | — | `out` | Use or create `/work/out/clip.pv`. Other outputs alongside it. |
| `/media/clip.mov` | `run` | `out` | Use or create `/work/out/run/clip.pv`. Other outputs alongside it. |
| `rel/clip.mov` | `run` | `/exports` | Use or create `/exports/run/clip.pv`. Other outputs alongside it. |
| `rel/clip.mov` (missing) | `run` | `/exports` | Track `/exports/run/clip.pv` if it exists. Preview and conversion require `/work/rel/clip.mov`. |
| `clip` | — | — | Look for the existing recording `/work/clip.pv`. |
| `clip` | `run` | — | Look only for `/work/run/clip.pv`. If it is missing, the recording shorthand fails. |
| `clip` | `run` | `/exports` | Look only for `/exports/run/clip.pv`. |
| `webcam` | `run` | `out` | The recording is `/work/out/run/webcam.pv`. |
| `basler` | `run` | `out` | The recording is `/work/out/run/basler.pv`. |
| — | `run` | `out` | Configure `/work/out/run/` for outputs. Tracking still requires a selected source. |

## Selecting the recording

A directly selected PV supplies both frames and PV metadata at the path given by `-i`. For that input, `-d` and `-p` place settings, results and exports. A missing PV at the selected path is an error.

For a raw movie, TRex derives one PV filename from the input or uses the name supplied with `-o`. AUTO opens that PV for tracking if it exists at the configured output path. Otherwise, AUTO requires the selected raw input to create it. Explicit tracking requires the PV to exist. Preview and conversion always use the selected raw files. If a raw file is missing, those actions are unavailable even when the derived PV can be tracked.

An output name (`-o`) is a literal basename for a raw source. Supplying it with a PV input is an error, as is explicitly requesting conversion of a PV.
A PV pattern must select one recording for tracking. A selection mixing raw inputs and PVs is invalid.
For a movie sequence, relative entries in a literal list use the same launch directory as a pattern.
For example, from `/work/survey`, both `["first.mov", "second.mov"]` and a `*.mov` pattern matching those files give the default name `survey.pv`.

## Locating the original movie

For raw conversion, `meta_source_path` records the selected input files. When TRex opens a PV directly, it can recover the original movie for playback, Preview and reconversion.

For example, open `/recordings/shoal.pv` with `output_dir = /work/lab`, `output_prefix = run` and `meta_source_path = media/raw.mov`. TRex tries `/recordings/media/raw.mov` first, then `/work/lab/run/media/raw.mov`. It next tries the movie identified by the PV header before checking the configured path relative to the launch directory. For a single filename, the final fallbacks are `/recordings/raw.mov` and `/work/lab/run/raw.mov`, in that order.

The loader puts the absolute paths it successfully opens in `meta_source_path`. Changing the output directory or prefix afterward preserves those selected files. An unmatched value keeps its original spelling. Camera names remain camera names.
When writing settings, PV metadata, results, or recent items, TRex stores absolute `meta_source_path` entries relative to the directory containing the PV if every entry falls within the configured parent-directory limit. For a new recording, TRex uses the directory chosen for the PV. Changing the output directory or prefix while tracking redirects exports and keeps `meta_source_path` relative to the open PV's directory. If any entry cannot be made relative within the limit, TRex keeps the absolute paths. Different Windows drives or network shares require absolute paths. Directory traversal follows the visible path components, preserving symlink names.
The animated background uses the selected raw files for playback. When a PV is opened directly, it can locate the original movie and keep that choice local to playback.

An absolute output prefix is invalid. Nested relative prefixes are supported.
With the same settings, passing a resolved path through the resolver again preserves the complete absolute path.
For example, `-i run/clip.mov -p run` gives `/work/run/run/clip.pv`. Each `run` has a distinct origin.
Resolving that PV or the export `/work/run/run/data/fish.csv` again preserves every component.

Visual identification writes checkpoints, progress weights, and NPZ training artifacts into `vi/` under the resolved output directory and prefix. For `-i /media/clip.pv -d out -p run`, the checkpoint base is `/work/out/run/vi/clip_weights`. If there are no checkpoints there, TRex also looks for older checkpoints directly in `/work/out/run/`. An explicitly selected checkpoint still uses model variants from the same directory.

## What the callers request

| Call with the effective `Configuration` | Expected result |
|---|---|
| `parse(purpose, paths, &config)` with a `PathArray` | Another `PathArray`. A registered array handler controls the lookup. The default expands from the launch directory and passes each absolute match to the scalar resolver, with the same settings. |
| `parse("input", path, &config)` | Locates the supplied input. An explicitly selected PV provides the recording at that location. |
| `settings::choose_output_name(source)` | One default PV filename for the selected input files, including a multi-file movie sequence. |
| `settings::choose_output_name(config)` | Uses the explicit output name when supplied, otherwise derives the default from the selected inputs. |
| `parse("output", path, &config)` | Places the supplied name under the output root and prefix. A supplied absolute path keeps its location. The filename and extension are preserved. |
| `parse("output", paths, &config)` with a `PathArray` | Anchors relative paths at the output root and prefix. Expands a pattern there and preserves the order of an explicit list. |
| `parse("project", paths, &config)` with a `PathArray` | Shortens absolute paths for storage when the whole value can be expressed relative to the PV directory. Uses the resolved output directory and prefix when a PV location is unavailable. Preserves expressions and literal lists. |

For `-i clip.mov`, conversion chooses the filename `clip.pv` before passing it to `parse("output", …)`. Passing `clip.mov` to that same location produces an output path ending in `clip.mov`.

By default, `PathArray` expands relative patterns in the launch directory, even after the process changes directory.
For example, expanding `clips/*.mov` yields relative names such as `clips/a.mov`.
When TRex launches from `/work`, `DataLocation::parse` passes `/work/clips/a.mov` to the registered resolver.
The returned array holds the resolver's results as literal paths. TRex and pvinfo recognize the scalar inputs `webcam` and `basler` as camera tokens before file resolution. An entry such as `["webcam"]` selects a literal file.

## Testing one rule

Each table row has a named Google Test case for selecting the recording and another for placing outputs.
For example, after building the Debug tests, run either command from the project root.

```sh
Application/build/Debug/test_tracking_filename_resolution --gtest_filter=PathTable/RecordingPathRules.SelectsRecording/PvWithPrefix
Application/build/Debug/test_tracking_filename_resolution --gtest_filter=PathTable/RecordingPathRules.PlacesOutputs/PvWithPrefix
```
