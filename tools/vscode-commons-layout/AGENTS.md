# Commons Layout VS Code extension

These rules apply within `tools/vscode-commons-layout/`. The repository root
instructions also apply.

## Editor and preview

- Keep highlighting, completion, and field definitions aligned with the actual
  DynamicGUI syntax. Use the existing tokenizer and provider tests when changing
  editor behavior.
- Keep preview behavior in the webview or the standalone
  `Application/src/commons/examples/layout_preview.cpp` executable. Preserve
  the shared Commons API and production DynamicGUI behavior. Use real TRex
  layouts as fixtures without editing them to make the preview work.
- Preview the pinned document's unsaved JSON or JSONC. Associate results with
  the document revision and keep the last valid render visible during a syntax
  error.
- Use automatic sample values and labeled placeholders for unavailable scene
  data or controls. Keep the rest of the layout visible. Simulated actions and
  setting edits stay in preview memory. Report unsupported actions when invoked,
  including actions on dynamic list rows.
- Fit the preview to the pane by default. Keep the renderer's layout coordinates
  stable while scaling the displayed canvas. Check input hit-testing at reduced
  scale and scrolling when a fixed zoom exceeds the pane.

## Build, package, and verify

- Run CMake configure or build only when explicitly authorized. Run commands
  from the TRex root, use the project-local Emscripten SDK, and target
  `layout_preview` in `Application/build_js`. See [README.md](README.md) for
  exact commands. Webview-only changes can reuse an existing renderer build.
- Use `package.py` for the release VSIX. It refreshes parameter completions,
  increments the patch version, and packages the renderer JavaScript, Wasm, and
  bundled fonts. Verify the archive and run the extension and packaging tests.
- Test renderer and interaction changes in desktop VS Code with the packaged
  assets. The threaded renderer requires a cold start with `--enable-coi` on
  the command line. VS Code ignores this flag in `argv.json`. Use a temporary
  profile for automated desktop tests and leave the user's running session
  alone unless they request changes to it.
