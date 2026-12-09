'use strict';

const vscode = acquireVsCodeApi();
const status = document.getElementById('status');
const details = document.getElementById('diagnostics');
const summary = document.getElementById('summary');
const issues = document.getElementById('issues');
const canvas = document.getElementById('canvas');
const viewport = document.getElementById('viewport');
const surface = document.getElementById('surface');
const tools = document.getElementById('preview-tools');
const zoom = document.getElementById('zoom');
const settingsPanel = document.getElementById('preview-settings');
const settingForm = document.getElementById('setting-form');
const settingName = document.getElementById('setting-name');
const settingType = document.getElementById('setting-type');
const settingValue = document.getElementById('setting-value');
const settingValueLabel = document.getElementById('setting-value-label');
const settingOptional = document.getElementById('setting-optional');
const settingUnset = document.getElementById('setting-unset');
const settingUnsetLabel = document.getElementById('setting-unset-label');
const settingChoices = document.getElementById('setting-choices');
const settingChoicesLabel = document.getElementById('setting-choices-label');
const settingEnum = document.getElementById('setting-enum');
const settingEnumLabel = document.getElementById('setting-enum-label');
const settingError = document.getElementById('setting-error');
const removeOverride = document.getElementById('remove-override');
const assets = document.body.dataset;
const layoutWidth = 1024;
const layoutHeight = 800;
let revision;
let lastErrorRevision;
let settings = new Map();
let editingSetting = false;

function startupError(message) {
    status.textContent = message;
    status.hidden = false;
}

function resize() {
    if (!viewport.clientWidth || !viewport.clientHeight) return;
    const scale = zoom.value === 'fit'
        ? Math.min(1, viewport.clientWidth / layoutWidth, viewport.clientHeight / layoutHeight)
        : Number(zoom.value);
    surface.style.width = `${layoutWidth * scale}px`;
    surface.style.height = `${layoutHeight * scale}px`;
}

function sizeRenderer() {
    // Commons' browser renderer uses two backing pixels per layout unit.
    canvas.width = layoutWidth * 2;
    canvas.height = layoutHeight * 2;
}

function showSettingError(message = '') {
    settingError.textContent = message;
    settingError.hidden = !message;
}

function enumChoices() {
    return settingChoices.value.split('\n').map(choice => choice.trim()).filter(Boolean);
}

function updateSettingInputs(selected = settingEnum.value) {
    const useEnum = settingType.value === 'enum';
    const unset = settingOptional.checked && settingUnset.checked;
    settingChoicesLabel.hidden = !useEnum;
    settingEnumLabel.hidden = !useEnum;
    settingValueLabel.hidden = useEnum;
    settingUnsetLabel.hidden = !settingOptional.checked;
    settingValue.disabled = unset;
    settingEnum.disabled = unset;
    settingValue.placeholder = { vec2: '[x, y]', bool: 'true or false', number: '0',
        array: '["one", "two"]', number_array: '[0, 2]' }[settingType.value] ?? '';

    if (useEnum) {
        const choices = enumChoices();
        settingEnum.replaceChildren(...choices.map(choice => {
            const option = document.createElement('option');
            option.value = choice;
            option.textContent = choice;
            return option;
        }));
        if (choices.includes(selected)) settingEnum.value = selected;
    }
}

function showSetting() {
    const entry = settings.get(settingName.value);
    settingType.value = entry?.type ?? 'string';
    settingValue.value = entry?.value ?? '';
    settingOptional.checked = entry?.optional === 'true';
    settingUnset.checked = settingOptional.checked && entry?.value === undefined;
    settingChoices.value = entry?.choices ? JSON.parse(entry.choices).join('\n') : '';
    updateSettingInputs(settingValue.value);
    removeOverride.disabled = entry?.type === undefined;
    editingSetting = false;
    showSettingError();
}

function sendText(text, callback) {
    const bytes = new TextEncoder().encode(text);
    const runtime = globalThis.Module;
    const ptr = runtime._malloc(bytes.length || 1);
    if (!ptr) {
        startupError('The update could not fit in preview memory.');
        return;
    }

    try {
        runtime.HEAPU8.set(bytes, ptr);
        callback(runtime, ptr, bytes.length);
    } finally {
        runtime._free(ptr);
    }
}

function sendSetting(type, value, optional = false, choices = []) {
    if (!settings.has(settingName.value)) return;
    editingSetting = false;
    showSettingError();
    sendText(JSON.stringify([settingName.value, type, value, optional, choices]), (runtime, ptr, length) =>
        runtime._preview_set_setting(ptr, length));
}

async function start() {
    if (!window.crossOriginIsolated || typeof SharedArrayBuffer !== 'function') {
        startupError('The Commons preview needs WebAssembly threads. Quit VS Code, then reopen the workspace with code --enable-coi .');
        return;
    }

    sizeRenderer();
    resize();
    zoom.addEventListener('change', resize);
    settingName.addEventListener('change', showSetting);
    settingForm.addEventListener('input', () => { editingSetting = true; });
    for (const control of [settingType, settingOptional, settingUnset]) {
        control.addEventListener('change', () => updateSettingInputs());
    }
    settingChoices.addEventListener('input', () => updateSettingInputs());
    settingForm.addEventListener('submit', event => {
        event.preventDefault();
        const useEnum = settingType.value === 'enum';
        const value = useEnum ? settingEnum.value : settingValue.value;
        const optional = settingOptional.checked;
        sendSetting(settingType.value, optional && settingUnset.checked ? null : value,
            optional, useEnum ? enumChoices() : []);
    });
    removeOverride.addEventListener('click', () => sendSetting('', null));
    // GLFW captures keyboard events on window. Leave form editing to the webview.
    for (const eventName of ['keydown', 'keypress', 'keyup']) {
        window.addEventListener(eventName, event => {
            if (settingsPanel.contains(event.target)) event.stopImmediatePropagation();
        }, true);
    }
    new ResizeObserver(() => requestAnimationFrame(resize)).observe(viewport);
    window.addEventListener('resize', resize);
    window.addEventListener('unhandledrejection', event => {
        const reason = event.reason?.message ?? String(event.reason);
        if (!reason.startsWith('Aborted('))
            startupError(`Commons preview failed: ${reason}`);
    });

    globalThis.Module = {
        canvas,
        locateFile(name) {
            if (name.endsWith('.wasm')) return assets.wasm;
            if (name.endsWith('.data')) return assets.package;
            throw new Error(`Unexpected preview asset: ${name}`);
        },
        postRun: [() => {
            sizeRenderer();
            status.hidden = true;
            tools.hidden = false;
            resize();
            requestAnimationFrame(resize);
            vscode.postMessage({ type: 'ready' });
        }],
        onAbort(reason) {
            startupError(`The Commons renderer stopped: ${reason || 'see the webview console for details'}.`);
        },
        previewDiagnostics(updatedRevision, showingLastLayout, diagnostics) {
            if (updatedRevision !== revision) return;
            showSettingError(diagnostics.find(issue => issue.kind === 'setting error')?.detail);
            details.hidden = diagnostics.length === 0;
            const layoutError = diagnostics.some(issue => issue.kind === 'layout error');
            summary.textContent = showingLastLayout ? 'Layout error · showing the last valid preview'
                : layoutError ? 'Layout error' : `Preview diagnostics (${diagnostics.length})`;
            if (layoutError && lastErrorRevision !== updatedRevision) {
                lastErrorRevision = updatedRevision;
                details.open = true;
            }
            issues.replaceChildren(...diagnostics.map(({ kind, detail }) => {
                const item = document.createElement('li');
                item.textContent = `${kind}: ${detail}`;
                return item;
            }));
        },
        previewSettings(snapshot) {
            const selected = settingName.value;
            const next = new Map(Object.entries(snapshot));
            const keysChanged = next.size !== settings.size || [...next.keys()].some(key => !settings.has(key));
            settings = next;
            if (keysChanged) {
                settingName.replaceChildren(...[...settings.keys()]
                    .sort((left, right) => left.localeCompare(right))
                    .map(key => {
                        const option = document.createElement('option');
                        option.value = key;
                        option.textContent = key;
                        return option;
                    }));
                if (settings.has(selected)) settingName.value = selected;
            }
            settingsPanel.hidden = settings.size === 0;
            if (!editingSetting || settingName.value !== selected) showSetting();
        }
    };

    window.addEventListener('message', event => {
        const message = event.data;
        if (message?.type !== 'layout' || typeof message.text !== 'string'
            || !Number.isInteger(message.revision) || (revision !== undefined && message.revision < revision)) return;
        sendText(message.text, (runtime, ptr, length) => {
            revision = message.revision;
            runtime._preview_set_layout(ptr, length, revision);
        });
    });

    // Emscripten also uses the main script URL to start its pthread workers.
    const response = await fetch(assets.script);
    if (!response.ok) throw new Error(`Could not load layout_preview.js (HTTP ${response.status}).`);
    const script = document.createElement('script');
    script.src = URL.createObjectURL(new Blob([await response.text()], { type: 'text/javascript' }));
    script.onerror = () => startupError('Could not start the Commons renderer script or its worker.');
    document.head.appendChild(script);
}

start().catch(error => startupError(error.message));
