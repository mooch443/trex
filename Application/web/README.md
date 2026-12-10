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

Use `build.sh standard` or `build.sh python` to build one edition. Ctrl-C stops
the server or interrupts the build. Rerun the same build command to resume.
`--serve` refreshes the installed site from the most recent build and sends
`Cache-Control: no-store` on localhost.

Standard starts with 256 MiB of Wasm memory by default. Python starts with
1,000 MiB. Both can grow as needed. Pass Emscripten linker settings after the
defaults with `--em-flags`.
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
