# TRex in the browser

## Build and run

From the repository root, activate the `trex` Conda environment if it provides
your build tools. Use macOS, Linux, or WSL. Run `Application/web/build.sh --help`
for the prerequisite list.

```sh
Application/web/build.sh
Application/web/build.sh --serve
```

Open [TRex on localhost](http://127.0.0.1:8173/index.html). The default build
installs an edition chooser at the combined site's root. Select **Launch Standard**
or **Launch Python**, or add `?edition=standard` or `?edition=python` to open an
edition directly. Single-edition installs open TRex directly.

Use `build.sh standard` or `build.sh python` to build one edition. The Python
edition links its extensions statically and includes WebGPU by default. Pass
`--no-webgpu` for static Python with CPU support only, or `--dynamic-site-packages`
for the Python edition that loads Wasm extensions at runtime. Ctrl-C stops
the server or interrupts the build. Rerun the same build command to resume.
`--serve` refreshes the installed site from the most recent build and sends
`Cache-Control: no-store` on localhost.

Standard starts with 256 MiB of Wasm memory by default. Python starts with
1,000 MiB. Both use `GROWABLE_ARRAYBUFFERS=2` and can grow as needed. Pass
Emscripten linker settings after the defaults with `--em-flags`.
Changing or omitting the flags on the next build updates the link without a
reset. The flags apply to the selected TRex editions.

```sh
Application/web/build.sh --em-flags '-sGROWABLE_ARRAYBUFFERS=1'
```

The static edition bundles its Python assets in `trex.data`. For a direct CMake
configuration with static Python and WebGPU, set `-DEMSCRIPTEN_STATIC_SITE_PACKAGES=ON`
and `-DUSE_WEBGPU=ON` with the matching SDK selected by `TREX_WEB_PYTHON_SDK`.

Both browser editions use the same prebuilt FFmpeg and x264 archives. Set
`TREX_WEB_CODECS_SDK` when running `build.sh` to use an extracted codec SDK
instead of downloading the pinned release. For a direct CMake configuration,
pass the same directory with `-DTREX_WEB_CODECS_SDK=/path/to/sdk`.
[Codec releases and corresponding source](https://github.com/mooch443/wasm-video-codecs/releases)

To prepare the combined upload with WebGPU in the Python edition, build both
editions and upload the contents of `Application/tmp/webui-site/install/web`,
including the edition chooser and both edition directories.

```sh
Application/web/build.sh all
```

### Browser Python and WebGPU

```sh
Application/web/build.sh all
Application/web/build.sh all --serve
```

WebGPU builds use the checksum-pinned [WasmTorchRuntime release](https://github.com/mooch443/wasm-torch-runtime/releases/tag/v0.1.4)
by default. To develop against a local checkout, run
`TREX_WEB_RUNTIME_SOURCE=Application/tmp/wasm-torch-runtime Application/web/build.sh all`.
The first source build prepares
the dependencies. Later builds reuse them for runtime source changes and skip the
SDK build when its inputs match. The local SDK goes into `sdk/trex-webgpu` in the checkout.

CPU builds use pinned releases. An explicit
`TREX_WEB_PYTHON_SDK` path takes precedence and uses that installed SDK directly.
The SDK uses TRex's OpenCV configuration and includes Python, NumPy, Torch and
the optional WebGPU backend. It packages checked-hash bytecode for the standard
library, site packages and shipped TRex scripts.

Choose **WebGPU** in the GPU settings or pass `-gpu_torch_device webgpu`
with `-gpu_torch_device_index 0`. Automatic selection uses the CPU when
the browser cannot provide a GPU. An explicit WebGPU selection reports a
device initialization failure.

Build with `--webgpu-smoke-test` to enable the TRex browser diagnostics. Open
each diagnostic in a fresh page.

| Query parameter | Check |
| --- | --- |
| `webgpu-smoke` | Run the fork's compute and readback check in a WebGPU build. |
| `webgpu-identity` | Exercise TRex's V200 training, validation, prediction, and checkpoint paths. |
| `webgpu-identity-cpu` | Run the same V200 workload on the CPU. |
| `webgpu-detection` | Compare YOLO26 detection and segmentation on the bundled sample across CPU and WebGPU. |
| `webgpu-unavailable` | Verify CPU selection and the explicit WebGPU error when adapter discovery fails. |

Run the standalone SDK's browser tests for device math, optimizer parity,
buffer reuse, device loss, and Python package coverage.
[Standalone browser runtime](https://github.com/mooch443/wasm-torch-runtime)

## Try the samples

In a fresh browser workspace, select **8guppies_20s** in Recent Items, then
**Track**. For **clip-0000** in the Python build, select a local compatible
`.pt` checkpoint under **Detection → Model**, then use **Preview** or
**Convert**. The browser fetches sample recordings and their settings when
you select them.

Each edition serves sample files under `assets/videos/`, menu movies under
`assets/gfx/`, and the default Recent Items list at `assets/recent-samples.json`.
You can replace these files on the deployed site without rebuilding Wasm.
TRex opens these files under `/content/`. Settings and results saved there persist
in the browser workspace and take precedence over a hosted file of the same name.
Deleting a local replacement reveals the hosted file. The default list seeds
fresh workspaces. The set of samples shipped by the build is defined in
[samples.cmake](samples.cmake).

The Python edition downloads the default YOLO26 checkpoints from Ultralytics
when they are selected and missing from the workspace. Use the existing model
field to select a local checkpoint.

Each edition has its own Recent Items on the same host and port. Python keeps
the workspace from earlier builds.
To see the defaults without changing your saved list, serve on an unused port
with `PORT=8177 Application/web/build.sh --serve`.

## Host the site

Upload the contents of the install directory printed by `build.sh` to an HTTPS
directory. For a Python-only build, including static Python, this is
`Application/tmp/webui-python-build/install/web`. A combined build writes to
`Application/tmp/webui-site/install/web`. Include the hidden `.htaccess` files
in each edition and its `assets/` directory. Apache serves the installed files
and generates the live asset listings. The Python server is only used for local
development.

On netcup, open **Apache & nginx Settings** for the TRex domain in the Webhosting
Control Panel. Enable **Proxy mode**, then turn off **Smart static files processing**
and **Serve static files directly by nginx** so requests reach Apache and use the
installed rules. These settings apply to the selected domain. [netcup web hosting guide](https://www.netcup.com/en/helpcenter/documentation/web-hosting/interface)

For an Apache server you administer, permit `AllowOverride Options Indexes FileInfo`
for the installation. On other hosts serve Wasm as `application/wasm`, send
`Cross-Origin-Opener-Policy: same-origin` and `Cross-Origin-Embedder-Policy: require-corp`,
and provide HEAD for individual assets and HTML directory indexes with links to
visible children. Block hidden path components and symlinks in the hosted asset tree.

Build public releases from published TRex and Commons commits so the page’s
**Source code and licenses** link matches the deployed build. Make the
corresponding source and license notices available alongside the site. See [TRex's NOTICE](../../NOTICE)
and [Ultralytics licensing](https://www.ultralytics.com/license) for the
Python build.
