# TRex recording and output paths

Keep this table and the path-resolution tests up to date together whenever the rules change.
Assume TRex was launched from `/work`. An em dash means the option was omitted.
If `launch_dir()` is empty, use the process's current working directory (`cwd()`) wherever these rules refer to the launch directory.
Relative inputs and relative output directories start at the launch directory.
The default output root is the original source's directory, or the launch directory for a camera.
`-p` appends a relative subdirectory to the output root. Outputs include settings, results and exports under `data/`.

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
| `rel/clip.mov` | `run` | — | Use or create `/work/rel/run/clip.pv`. Other outputs alongside it. |
| `/media/clip.mov` | `run` | — | Use or create `/media/run/clip.pv`. Other outputs alongside it. |
| `/media/clip.mov` | — | `out` | Use or create `/work/out/clip.pv`. Other outputs alongside it. |
| `/media/clip.mov` | `run` | `out` | Use or create `/work/out/run/clip.pv`. Other outputs alongside it. |
| `rel/clip.mov` | `run` | `/exports` | Use or create `/exports/run/clip.pv`. Other outputs alongside it. |
| `clip` | — | — | Look for the existing recording `/work/clip.pv`. |
| `clip` | `run` | — | Look only for `/work/run/clip.pv`. If it is missing, the recording shorthand fails. |
| `clip` | `run` | `/exports` | Look only for `/exports/run/clip.pv`. |
| `webcam` | `run` | `out` | The recording is `/work/out/run/webcam.pv`. `basler` follows the same rule. |
| — | `run` | `out` | Configure `/work/out/run/` for outputs. Tracking still requires a selected source. |

An explicit PV supplies both frames and PV metadata. A recording of the same name under the output directory cannot replace a missing explicit PV.
For a movie, AUTO tracks the existing derived PV or converts the raw source there if needed. Explicit tracking requires the recording to exist.
An output name (`-o`) is a literal basename for a raw source. Supplying it with a PV input is an error, as is explicitly requesting conversion of a PV.
A PV pattern must select one recording for tracking. A selection mixing raw inputs and PVs is invalid.
For a movie sequence, relative entries in a literal list use the same launch directory as a pattern.
For example, from `/work/survey`, both `["first.mov", "second.mov"]` and a `*.mov` pattern matching those files give the default name `survey.pv`.

After merging settings, the loader puts the absolute files it successfully opens in `meta_source_path`. When opening `/recordings/shoal.pv` with `output_dir = /work/lab` and `output_prefix = run`, TRex tries `media/raw.mov` at `/recordings/media/raw.mov` first, then at `/work/lab/run/media/raw.mov`. It next tries the movie identified by the PV header before checking the configured path relative to the launch directory. For a single filename, the final fallbacks are `/recordings/raw.mov` and `/work/lab/run/raw.mov`, in that order. Changing the output directory or prefix afterward preserves those selected files. An unmatched value keeps its original spelling. Camera names remain camera names.
When writing settings, PV metadata, results, or recent items, TRex stores absolute `meta_source_path` entries relative to the directory containing the PV if every entry falls within the configured parent-directory limit. For a new recording, TRex uses the directory chosen for the PV. Changing the output directory or prefix while tracking redirects exports and keeps `meta_source_path` relative to the open PV's directory. If any entry cannot be made relative within the limit, TRex keeps the absolute paths. Different Windows drives or network shares require absolute paths. Directory traversal follows the visible path components, preserving symlink names.
The animated background can also locate the movie for playback. It keeps that choice local and preserves both `source` and `meta_source_path`.

An absolute output prefix is invalid. Nested relative prefixes are supported.
With the same settings, passing a resolved path through the resolver again preserves the complete absolute path.
For example, `-i run/clip.mov -p run` gives `/work/run/run/clip.pv`. Each `run` has a distinct origin.
Resolving that PV or the export `/work/run/run/data/fish.csv` again preserves every component.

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
