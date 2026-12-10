# Commons Layout Expressions

Highlights commons expressions inside JSON layout string values. Function names,
variables, numbers, boolean values, separators and quoted literals use your VS
Code theme's code colours. Built-in DynamicGUI element types also get type
colours and completion suggestions. Known fields are highlighted for their owning
control, with field completion, value suggestions and hover help.

```json
{
  "text": "Hello {name}",
  "size": "{+:10:{*:2:{width}}}",
  "tooltip": "{if:{ready}:Hello {name}:'Waiting {name}'}"
}
```

In the last example, `if`, `ready` and the unquoted `name` are code. The
single-quoted `'Waiting {name}'` remains literal text. Highlighting begins as
soon as you type `{`, including before the expression or JSON string is closed.

## Install

In VS Code, open **Extensions**, select **… → Install from VSIX…**, and choose
`commons-layout.vsix`. To install or replace the local extension:

```sh
code --install-extension tools/vscode-commons-layout/commons-layout.vsix --force
```

Open a layout file in **JSON** or **JSON with Comments** mode. The extension
adds expression colours to that mode, preserving JSON formatting and validation.

## File selection

The default patterns are `**/*layout*.json` and `**/*layout*.jsonc`, covering
files such as `tracking_layout.json` and `settings_layout.json`. To include
differently named layouts, set this in your VS Code settings:

```json
"commonsLayout.filePatterns": [
  "**/*layout*.json",
  "**/*layout*.jsonc",
  "**/my_gui.json"
]
```

Changes take effect immediately. Use `[]` to disable highlighting and completion,
or `"**/*.json"` to include every JSON file. Unrecognised JSON property names
and comments keep their normal highlighting.

## Live preview

Open a JSON or JSONC layout and run **Commons Layout: Open Preview to the Side**
from the Command Palette. The pane follows unsaved edits to that document. A
syntax error shows a diagnostic and keeps the last valid layout visible.
**Fit** scales the 1024 × 800 preview to the available pane. Choose a fixed
zoom level to inspect details and scroll when the preview exceeds the pane.

The preview supplies sample values and reports unavailable settings, scene
controls, images and actions. Expand **Preview settings** below the canvas
to choose a setting discovered in the layout. Settings start as empty
strings. Choose **Boolean** for `true` or `false`, **Number** for a finite
number, **Location (Vec2)** for `[x, y]`, **String array** for values such as
`["one", "two"]`, or **Number array** for values such as `[0, 2]`. For
**Enum**, enter one choice per line, then pick a value. The enum's selected
choice is stored as a string.

Check **Optional** to allow **No value**. Both `{global.name}` expressions
and labeled fields read from the preview settings map. **Remove override**
restores the declared default or an empty string. These edits and simulated
setting actions affect preview memory for that pane.

A settings control with an empty `var`, or a combobox without its own
options, opens a searchable picker for the preview's global parameters.
Image controls use a bundled frame from the spring welcome movie when their
source is unavailable.
The `video` and `processed_video` controls loop a bundled pixel-art dinosaur
walk in place of the video file or image sequence. The preview also accepts
`preprocessed_video` as an alias. Adjust `size`, `frame_seconds`, or `alpha` in the
layout to change the preview dimensions, playback speed, or opacity.

Put reusable defaults in a top-level `preview_settings` object alongside
`objects`. The standalone preview reads this section. Each entry supplies
a JSON `default` and can specify a `type` of `string`, `bool`, `number`,
`vec2`, `array` (strings), `number_array`, or `enum`. The default type is
`string`.
Use `"optional": true` to allow a `null` default. Enum entries also need
`choices`. Temporary overrides take precedence while the pane is open.

```jsonc
{
  "preview_settings": {
    "gui_show_timeline": { "type": "bool", "default": true },
    "gui_mode": {
      "type": "enum",
      "choices": ["tracking", "raw", "annotate"],
      "default": "tracking"
    },
    "sample_location": { "type": "vec2", "optional": true, "default": null }
  },
  "objects": []
}
```

Use a top-level `preview_variables` object to supply sample scene data. Its
values are JSON literals. For example, `"analysis_range": {"start": 20,
"end": 280}` provides `{analysis_range.start}` and `{analysis_range.end}`,
and an array can provide items for a list or loop. These samples are scoped
to the open layout. Built-in expressions and layout-local variables keep
their normal behavior.

The preview requires a VS Code desktop
webview with cross-origin isolation for WebAssembly threads. If the pane
reports that isolation is unavailable, quit VS Code and reopen the workspace
from the repository root with `code --enable-coi .`.

## Element types

Inside a `"type": "..."` value, built-in DynamicGUI names such as `button`,
`textfield` and `vlayout` use your theme's type colour. Opening the value's
quote triggers completion suggestions; use **Ctrl+Space** to request them while
editing an existing value. Accepting a suggestion replaces the value and keeps
its JSON quotes intact.

The built-in names are `each`, `condition`, `vlayout`, `hlayout`,
`floatinglayout`, `gridlayout`, `collection`, `line`, `button`, `circle`,
`text`, `stext`, `rect`, `textfield`, `checkbox`, `settings`, `combobox`,
`image`, `list` and `taglist`.

The TRex `video` and `processed_video` controls are also suggested. Suggestions apply to the configured
layout files, excluding comments, other string fields and top-level `locals`
declarations.

## Control fields

Known field names use your theme's keyword colour. Recognition follows the
owning control: `action` is known on a button, `on_text_changed` on a textfield,
and `radius` on a circle. Property order does not matter. Nested `font`, list
templates, row styles, tag-list input styles and layout defaults have their own
field sets. Unknown fields and custom control properties retain normal JSON
colouring; this is editing assistance, not runtime validation.

Open a quoted property name or press **Ctrl+Space** inside it to suggest fields
for that object. Fields already present are omitted. New fields include a value
placeholder; completing an existing field name preserves its value. Hover a
known field for a short explanation and an example value.

TRex parameter names are suggested in the `var` value of a `settings` control
and after `{global.` in expressions. The catalog comes from the registrations
in `Application/src/tracker/core/default_config.cpp` and includes platform-specific parameters.

For path-array settings, use `"preview": {"show": true}` to display matching
paths. Text fields support `placeholder`. Scrollable controls accept
`scrollable` and `scroll_offset`, controls using the `draggable` module accept
`initial_pos`, and a condition's direct branches accept `select_on_show`.

Value completion also covers font styles, font alignment, layout alignment,
floating-layout policies and pointer-event policies. For example, `vlayout`
offers `left`, `center`, `right`, while `hlayout` offers `top`, `center`, `bottom`.

To customise known-field colouring, set the `commonsField` rule in
`editor.semanticTokenColorCustomizations`.

## Actions

Action values use `name:arguments` without outer braces. For example,
`"action": "set:gui_run:true"` highlights the command, separators and arguments,
and `"action": "reset_settings"` highlights the command without parameters.
Nested expressions such as `"action": "set:value:{text}"` retain their own
highlighting. Fully braced generated commands use normal expression syntax.

The same rules apply to `on_text_changed`, `hover`, `unhover`, `drag`, `click`,
`deselect`, `add_action` and `remove_action` string values.

## Quoting and escaping

- Single quotes suppress expression highlighting, including inside arrays.
- JSON's outer double quotes do not suppress expressions. Double quotes within
  the decoded template also do not create template literals.
- JSON escapes are decoded first. In ordinary template text, a backslash is
  literal, so the JSON value `"\\{name}"` displays a backslash followed by the
  value of `name`. Write `"'{name}'"` to display the braces and name literally.
- Unicode JSON escapes follow the same rules as their decoded characters.
- Template escapes use normal string colouring, and escaped brackets do not
  contribute to nesting.
- The preview evaluates expressions with the Commons renderer.

## Colours

The extension uses VS Code's standard semantic token colours for types,
functions, variables, parameters, numbers, keywords, strings and operators. It enables
semantic highlighting by default for JSON and JSON with Comments. An explicit
user setting takes precedence; if you have disabled semantic highlighting,
enable `editor.semanticHighlighting.enabled` for those language modes.

Expression braces `{…}` and collection brackets `[…]` inside expressions or
actions are also coloured by nesting depth. Square brackets in ordinary text
remain plain text. Each matching pair has the same colour; deeper levels cycle
through the first three bracket colours of your theme. Quoted and escaped
brackets do not affect the nesting. Colours update as you type, and an
unexpected closing bracket uses the theme's unexpected-bracket colour.

To customise this palette, change `editorBracketHighlight.foreground1`,
`editorBracketHighlight.foreground2` and `editorBracketHighlight.foreground3`
in `workbench.colorCustomizations`. Outer JSON brackets retain VS Code's
normal bracket colouring.

The contents of the innermost bracketed expression containing the cursor get a
background highlight, excluding its opening and closing brackets. Moving out of a nested
expression returns the highlight to its enclosing layer. Unbraced action values
act as an outer layer of their own. This also works with multiple cursors.
Quoted, escaped and unmatched brackets do not create layers. The background
uses `editorBracketMatch.background` from your theme.

## Development

There are no runtime dependencies or compilation steps. From the repository
root, run the tokenizer checks with Node.js 18 or newer:

```sh
node --test tools/vscode-commons-layout/test/*.test.js
```

The preview build uses the configured Emscripten directory at
`Application/build_js`. With the project-local SDK active, configure the
directory for the preview and build the target from the repository root:

```sh
conda activate trex
source Application/tmp/commons-emscripten/emsdk/emsdk_env.sh
emcmake cmake -S Application/src/commons -B Application/build_js -G Ninja \
  -C Application/tmp/commons-emscripten/initial-cache.cmake \
  -DCOMMONS_BUILD_LAYOUT_PREVIEW=ON
cmake --build Application/build_js --target layout_preview
```

The renderer files are written to `Application/build_js/layout_preview/`.
Building `test_gui` writes the uploadable demo to `Application/build_js/test_gui/`,
including `index.html` and the Apache `.htaccess` file. `simple_gui` writes its
renderer files to `Application/build_js/simple_gui/`.

From the repository root, package the extension and the renderer with:

```sh
KMP_DUPLICATE_LIB_OK=TRUE conda run -n trex python tools/vscode-commons-layout/package.py
```

Each run refreshes `parameters.json`, increments the internal patch version in `package.json` and the VSIX
manifest, overwrites `commons-layout.vsix`, and removes older numbered packages.
The package contains the editor features, preview webview, built renderer,
bundled fonts and sample media, this README and the repository's GPL licence.

Check the packaging workflow with:

```sh
KMP_DUPLICATE_LIB_OK=TRUE conda run -n trex python tools/vscode-commons-layout/test/package_test.py
```

The highlighting API and theme behaviour are described in the
[VS Code semantic highlighting guide](https://code.visualstudio.com/api/language-extensions/semantic-highlight-guide).
