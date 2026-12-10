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
installs both editions and opens Standard on every device. Select **Python
version** at the bottom of the page, or add `?edition=python` to the launch URL
to open it directly.

Use `build.sh standard` or `build.sh python` to build one edition. Ctrl-C stops
the server or interrupts the build. Rerun the same build command to resume.
`--serve` refreshes the installed site from the most recent build and sends
`Cache-Control: no-store` on localhost.

Pass Emscripten linker settings after the defaults with `--em-flags`.
Changing or omitting the flags on the next build updates the link without a
reset. The flags apply to the selected TRex editions.

```sh
Application/web/build.sh --em-flags '-sGROWABLE_ARRAYBUFFERS=1'
```

To link the bundled Python extensions into the wasm32 executable, pass
`--static-site-packages` when building the Python edition or both editions.
For a direct CMake configuration, use `-DEMSCRIPTEN_STATIC_SITE_PACKAGES=ON`
with the browser dependency outputs already in place. The default is `OFF`.
The static edition downloads its Python assets with `trex.data` and does
not load Wasm side modules at runtime.

## Try the samples

In a fresh browser workspace, select **8guppies_20s** in Recent Items, then
**Track**. For **clip-0000** in the Python build, select a local compatible
`.pt` checkpoint under **Detection → Model**, then use **Preview** or
**Convert**. Edit [samples.cmake](samples.cmake) and rebuild to change the
bundled files or initial Recent Items.

The Python edition downloads the default YOLO26 checkpoints from Ultralytics
when they are selected and missing from the workspace. Use the existing model
field to select a local checkpoint.

Each edition has its own Recent Items on the same host and port. Python keeps
the workspace from earlier builds.
To see the defaults without changing your saved list, serve on an unused port
with `PORT=8177 Application/web/build.sh --serve`.

## Host the site

Copy the contents of `Application/tmp/webui-site/install/web`, including
`.htaccess` on Apache. On other hosts set
`Cross-Origin-Opener-Policy: same-origin` and
`Cross-Origin-Embedder-Policy: require-corp`, and serve Wasm as
`application/wasm`.

Build public releases from published TRex and Commons commits so the page’s
**Source code and licenses** link matches the deployed build. Make the
corresponding source and license notices available alongside the site. See [TRex's NOTICE](../../NOTICE)
and [Ultralytics licensing](https://www.ultralytics.com/license) for the
Python build.
