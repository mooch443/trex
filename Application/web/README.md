# TRex in the browser

## Build and run

From the repository root, activate the `trex` Conda environment if it provides
your build tools. Use macOS, Linux, or WSL. Run `Application/web/build.sh --help`
for the prerequisite list.

```sh
Application/web/build.sh python
Application/web/build.sh python --serve
```

Open [TRex on localhost](http://127.0.0.1:8173/index.html). Use `standard` in
both commands for the build without embedded Python. Ctrl-C stops the server
or interrupts the build. Rerun the same build command to resume.
`--serve` refreshes the installed site from the most recent build.

## Try the samples

In a fresh browser workspace, select **8guppies_20s** in Recent Items, then
**Track**. For **clip-0000** in the Python build, select a local compatible
`.pt` checkpoint under **Detection → Model**, then use **Preview** or
**Convert**. Edit [samples.cmake](samples.cmake) and rebuild to change the
bundled files or initial Recent Items.

Each browser profile saves Recent Items separately for each host and port.
To see the defaults without changing your saved list, serve on an unused port
with `PORT=8177 Application/web/build.sh python --serve`.

## Host the site

Copy the contents of the printed `install/web` directory, including
`.htaccess` on Apache. On other hosts set
`Cross-Origin-Opener-Policy: same-origin` and
`Cross-Origin-Embedder-Policy: require-corp`, and serve Wasm as
`application/wasm`.

Build public releases from published TRex and Commons commits so the page’s
**Source code and licenses** link matches the deployed build. Make the
corresponding source and license notices available alongside the site. See [TRex's NOTICE](../../NOTICE)
and [Ultralytics licensing](https://www.ultralytics.com/license) for the
Python build.
