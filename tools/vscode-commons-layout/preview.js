'use strict';

const escapeAttribute = value => String(value).replace(/[&"<>]/g, c =>
    ({ '&': '&amp;', '"': '&quot;', '<': '&lt;', '>': '&gt;' })[c]);

function registerPreview(vscode, context) {
    const panels = new Map();
    const open = vscode.commands.registerCommand('commonsLayout.openPreview', async () => {
        const document = vscode.window.activeTextEditor?.document;
        if (!document || !['json', 'jsonc'].includes(document.languageId)) {
            vscode.window.showInformationMessage('Open a JSON or JSONC layout to preview it.');
            return;
        }

        const key = document.uri.toString();
        const existing = panels.get(key);
        if (existing) {
            existing.reveal(vscode.ViewColumn.Beside);
            return;
        }

        const media = vscode.Uri.joinPath(context.extensionUri, 'media');
        const renderer = vscode.Uri.joinPath(media, 'renderer');
        try {
            await vscode.workspace.fs.stat(vscode.Uri.joinPath(renderer, 'layout_preview.wasm'));
        } catch {
            vscode.window.showErrorMessage('The Commons Layout VSIX needs the layout_preview renderer assets.');
            return;
        }
        if (panels.has(key)) {
            panels.get(key).reveal(vscode.ViewColumn.Beside);
            return;
        }

        const title = document.uri.path.split('/').pop() || 'Layout';
        const panel = vscode.window.createWebviewPanel(
            'commonsLayout.preview', `Preview ${title}`, vscode.ViewColumn.Beside,
            { enableScripts: true, localResourceRoots: [media] }
        );
        panels.set(key, panel);

        let ready = false;
        let timer;
        const sendLayout = () => {
            if (ready)
                void panel.webview.postMessage({ type: 'layout', revision: document.version, text: document.getText() });
        };
        const edits = vscode.workspace.onDidChangeTextDocument(event => {
            if (event.document !== document || !event.contentChanges.length) return;
            clearTimeout(timer);
            timer = setTimeout(sendLayout, 150);
        });
        const close = vscode.workspace.onDidCloseTextDocument(closed => {
            if (closed === document) panel.dispose();
        });
        const messages = panel.webview.onDidReceiveMessage(message => {
            if (message?.type !== 'ready') return;
            ready = true;
            sendLayout();
        });
        panel.onDidDispose(() => {
            clearTimeout(timer);
            edits.dispose();
            close.dispose();
            messages.dispose();
            panels.delete(key);
        });

        const uri = (root, path) => escapeAttribute(panel.webview.asWebviewUri(vscode.Uri.joinPath(root, path)));
        const source = escapeAttribute(panel.webview.cspSource);
        panel.webview.html = `<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src ${source} blob: 'wasm-unsafe-eval'; worker-src blob:; connect-src ${source}; style-src ${source};">
<link rel="stylesheet" href="${uri(media, 'layout-preview.css')}">
<title>Commons Layout Preview</title>
</head>
<body data-script="${uri(renderer, 'layout_preview.js')}" data-wasm="${uri(renderer, 'layout_preview.wasm')}" data-package="${uri(renderer, 'layout_preview.data')}">
<p id="status" role="status">Starting the layout preview…</p>
<div id="preview-tools" hidden>
  <label for="zoom">Zoom</label>
  <select id="zoom">
    <option value="fit" selected>Fit</option>
    <option value="0.5">50%</option>
    <option value="0.75">75%</option>
    <option value="1">100%</option>
    <option value="1.25">125%</option>
    <option value="1.5">150%</option>
    <option value="2">200%</option>
  </select>
</div>
<details id="diagnostics" hidden>
  <summary id="summary">Preview diagnostics</summary>
  <ul id="issues"></ul>
</details>
<div id="viewport">
  <div id="surface"><canvas id="canvas" tabindex="0" aria-label="Commons layout preview"></canvas></div>
</div>
<details id="preview-settings" hidden>
  <summary>Preview settings</summary>
  <form id="setting-form">
    <label>Setting <select id="setting-name"></select></label>
    <label>Type <select id="setting-type">
      <option value="string">String</option>
      <option value="vec2">Location (Vec2)</option>
      <option value="bool">Boolean</option>
      <option value="number">Number</option>
      <option value="array">String array</option>
      <option value="number_array">Number array</option>
      <option value="enum">Enum</option>
    </select></label>
    <label class="setting-check"><input id="setting-optional" type="checkbox"> Optional</label>
    <label id="setting-unset-label" class="setting-check" hidden><input id="setting-unset" type="checkbox"> No value</label>
    <label id="setting-choices-label" hidden>Choices (one per line) <textarea id="setting-choices" rows="2"></textarea></label>
    <label id="setting-enum-label" hidden>Value <select id="setting-enum"></select></label>
    <label id="setting-value-label">Value <input id="setting-value" type="text"></label>
    <button type="submit">Set</button>
    <button id="remove-override" type="button" disabled>Remove override</button>
  </form>
  <output id="setting-error" role="status" hidden></output>
</details>
<script src="${uri(media, 'layout-preview.js')}"></script>
</body>
</html>`;
    });
    context.subscriptions.push(open, {
        dispose() {
            for (const panel of panels.values()) panel.dispose();
        }
    });
}

module.exports = { registerPreview };
