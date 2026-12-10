'use strict';

const assert = require('node:assert/strict');
const test = require('node:test');
const { registerPreview } = require('../preview');

test('a preview sends unsaved edits from its pinned document', async () => {
    let command, onEdit, onClose, onMessage, onDispose;
    const sent = [];
    const disposals = [];
    const disposable = name => ({ dispose() { disposals.push(name); } });
    const uri = path => ({ path, toString: () => path });
    const document = { uri: uri('/layouts/settings.jsonc'), languageId: 'jsonc', version: 1 };
    let text = '{ "objects": [] }';
    document.getText = () => text;
    const panel = {
        reveal() {},
        onDidDispose(callback) { onDispose = callback; },
        dispose() { onDispose(); },
        webview: {
            cspSource: 'https://webview.example',
            asWebviewUri: resource => `https://webview.example${resource.path}`,
            postMessage: message => { sent.push(message); },
            onDidReceiveMessage(callback) {
                onMessage = callback;
                return disposable('messages');
            }
        }
    };
    const vscode = {
        commands: { registerCommand(name, callback) {
            assert.equal(name, 'commonsLayout.openPreview');
            command = callback;
            return disposable('command');
        } },
        Uri: { joinPath: (base, child) => uri(`${base.path}/${child}`) },
        ViewColumn: { Beside: -2 },
        window: {
            activeTextEditor: { document },
            createWebviewPanel(id, title, column, options) {
                assert.equal(title, 'Preview settings.jsonc');
                assert.equal(column, -2);
                assert.deepEqual(options.localResourceRoots.map(root => root.path), ['/extension/media']);
                return panel;
            }
        },
        workspace: {
            fs: { stat: async () => ({}) },
            onDidChangeTextDocument(callback) { onEdit = callback; return disposable('edits'); },
            onDidCloseTextDocument(callback) { onClose = callback; return disposable('close'); }
        }
    };

    registerPreview(vscode, { extensionUri: uri('/extension'), subscriptions: [] });
    await command();
    assert.match(panel.webview.html, /media\/renderer\/layout_preview\.wasm/);
    assert.deepEqual(sent, []);
    onMessage({ type: 'ready' });
    assert.deepEqual(sent, [{ type: 'layout', revision: 1, text }]);

    onEdit({ document: { uri: uri('/layouts/other.json') }, contentChanges: [{}] });
    document.version = 2;
    text = '// Unsaved edit\n{ "objects": [] }';
    onEdit({ document, contentChanges: [{}] });
    document.version = 3;
    text = '// Latest unsaved edit\n{ "objects": [] }';
    onEdit({ document, contentChanges: [{}] });
    await new Promise(resolve => setTimeout(resolve, 175));

    assert.deepEqual(sent.at(-1), { type: 'layout', revision: 3, text });
    assert.equal(sent.length, 2);
    onClose(document);
    assert.deepEqual(disposals, ['edits', 'close', 'messages']);
});
