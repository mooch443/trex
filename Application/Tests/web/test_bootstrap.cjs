const {test} = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');

test('the combined launcher waits for a choice and honors explicit edition links', () => {
    const html = fs.readFileSync(path.join(__dirname, '../../web/launch.html'), 'utf8');
    const script = html.match(/<script>([\s\S]*?)<\/script>/)[1];
    const links = new Map([...html.matchAll(/<a\b[^>]*>/g)].map(([tag]) =>
        [tag.match(/\bid="([^"]+)"/)[1], tag.match(/\bhref="([^"]+)"/)[1]]));
    const redirects = [];
    function open(search) {
        vm.runInNewContext(script, {
            URLSearchParams, location: {search, replace: url => redirects.push(url)},
            document: {getElementById: id => ({href: links.get(id)})}
        });
    }

    open('');
    open('?edition=unknown');
    assert.deepEqual(redirects, []);
    open('?edition=standard');
    open('?edition=python');
    assert.deepEqual(redirects, ['standard/index.html?switch-edition', 'python/index.html']);
});

test('a touch display renders at its physical resolution in both orientations', () => {
    const html = fs.readFileSync(path.join(__dirname, '../../web/index.html'), 'utf8');
    const script = html.match(/<script>([\s\S]*?)<\/script>/)[1];
    const canvas = {clientWidth: 390, clientHeight: 844};
    const observer = class { observe() {} };
    const page = {
        document: {getElementById: id => id === 'canvas' ? canvas : {}},
        ResizeObserver: observer, MutationObserver: observer, devicePixelRatio: 3,
        matchMedia: query => ({matches: query === '(pointer: coarse)'}), addEventListener() {}
    };
    page.window = page;
    vm.runInNewContext(script, page);
    assert.deepEqual([canvas.width, canvas.height], [1170, 2532]);

    canvas.clientWidth = 844;
    canvas.clientHeight = 390;
    page.resize();
    assert.deepEqual([canvas.width, canvas.height], [2532, 1170]);
});

test('the page reports both bootstrap transfers while Wasm is still streaming', async () => {
    const html = fs.readFileSync(path.join(__dirname, '../../web/index.html'), 'utf8');
    const script = html.match(/<script>([\s\S]*?)<\/script>/)[1]
        .replaceAll('@web_wasm_bytes@', '8').replaceAll('@web_data_bytes@', '16')
        .replaceAll('@web_workspace@', '/app');
    const status = {};
    let finishWasm;
    const wasm = new ReadableStream({start(controller) {
        controller.enqueue(Uint8Array.of(0, 97, 115, 109));
        finishWasm = () => { controller.enqueue(Uint8Array.of(1, 0, 0, 0)); controller.close(); };
    }});
    const requests = [];
    const fetch = async input => {
        requests.push(input);
        return input === 'trex.wasm'
            ? new Response(wasm, {headers: {'Content-Type': 'application/wasm', 'Content-Encoding': 'gzip', 'Content-Length': '28'}})
            : new Response(new Uint8Array(16));
    };
    const observer = class { observe() {} };
    const scripts = [];
    const page = {
        document: {baseURI: 'https://example.test/edition/', getElementById: id => id === 'status' ? status : {},
            head: {appendChild: script => scripts.push(script.src)}, createElement: () => ({})},
        MutationObserver: observer, ResizeObserver: observer, crossOriginIsolated: true, addEventListener() {},
        fetch, Request, Response, TransformStream, URL, URLSearchParams, console
    };
    page.window = page;
    vm.runInNewContext(script, page);
    assert.deepEqual(scripts, ['trex.js']);
    const response = await page.fetch('trex.wasm');
    const compiled = WebAssembly.instantiateStreaming(response);
    await (await page.fetch('trex.data')).arrayBuffer();
    await new Promise(resolve => setImmediate(resolve));
    try {
        assert.match(status.textContent || '', /trex\.wasm\s+50%/);
        assert.match(status.textContent, /trex\.data\s+100%/);
    } finally { finishWasm(); }
    assert.ok((await compiled).module instanceof WebAssembly.Module);
    assert.deepEqual(requests, ['trex.wasm', 'trex.data']);
    assert.equal(status.textContent, 'Starting TRex…');
    page.Module.onRuntimeInitialized();
    assert.equal(status.hidden, true);
    assert.equal(page.fetch, fetch);
});

function openEdition(storage = new Map(), search = '') {
    const html = fs.readFileSync(path.join(__dirname, '../../web/diagnostics.html'), 'utf8');
    const script = html.match(/<script>([\s\S]*?)<\/script>/)[1].replaceAll('@web_workspace@', '/app-standard');
    const elements = {};
    const events = {};
    const scripts = [];
    const observer = class { observe() {} };
    const page = {
        document: {getElementById: id => elements[id] ||= {hidden: true},
            head: {appendChild: script => scripts.push(script.src)}, createElement: () => ({})},
        MutationObserver: observer, ResizeObserver: observer, crossOriginIsolated: true,
        addEventListener(name, callback) { events[name] = callback; },
        sessionStorage: {
            setItem: (key, value) => storage.set(key, value),
            getItem: key => storage.get(key),
            removeItem: key => storage.delete(key)
        },
        WebGL2RenderingContext: class {}, requestAnimationFrame() {},
        setInterval(callback, ms) { page.interval = {callback, ms}; },
        FS: {
            readFile: () => fs.readFileSync(path.join(__dirname, '../../src/tracker/welcome_layout.json'), 'utf8'),
            writeFile: (name, data) => { page.layout = JSON.parse(data); }
        },
        setTimeout(callback, ms) { page.timer = {callback, ms}; },
        callMain() { page.started = true; },
        performance: {now: () => 0, getEntriesByType: () => []},
        fetch: async () => ({ok: true, text: async () => ''}),
        HEAPU8: {byteLength: 2000 * 1048576},
        URLSearchParams, location: {search, pathname: '/diagnostics.html'}, console: {error() {}, info() {}}
    };
    page.window = page;
    page.localStorage = page.sessionStorage;
    vm.runInNewContext(script, page);
    return {elements, events, scripts, module: page.Module, page};
}

test('Stop and show log saves a confirmed manual finish and opens the report without restarting TRex', () => {
    const storage = new Map();
    const live = openEdition(storage, '?test=A');
    live.module.onRuntimeInitialized();
    let reloaded = false;
    live.page.location.reload = () => { reloaded = true; };
    live.elements.finish.onclick();
    assert.equal(reloaded, true);
    live.events.pagehide();
    const saved = openEdition(storage, '?test=A');
    assert.deepEqual(saved.scripts, []);
    assert.match(saved.elements.details.textContent, /Stopped manually · no crash/);
    assert.match(saved.elements.details.textContent, /main started/);
    assert.equal(saved.elements.finish.hidden, true);
});

test('leaving the page normally is distinct from losing a running session', () => {
    const storage = new Map();
    const live = openEdition(storage);
    assert.match(openEdition(storage).elements.details.textContent, /Interrupted · cause unknown/);
    live.events.pagehide();
    assert.match(openEdition(storage).elements.details.textContent, /Page left or reloaded/);
});

test('Copy all includes the live timeline and copies the saved report exactly after reload', async () => {
    const storage = new Map();
    const live = openEdition(storage);
    live.module.printErr('Worker stopped');
    let copied;
    const navigator = {clipboard: {writeText: async text => { copied = text; }}};
    live.page.navigator = navigator;
    await live.elements['copy-all'].onclick();
    assert.match(copied, /frames with draws/);
    assert.match(copied, /runtime events/);
    assert.match(copied, /Worker stopped/);

    const saved = openEdition(storage);
    saved.page.navigator = navigator;
    copied = undefined;
    assert.equal(saved.elements['copy-all'].hidden, true);
    await saved.elements['copy-report'].onclick();
    assert.equal(copied, saved.elements.details.textContent);
    assert.equal(saved.elements['copy-report'].textContent, 'Copied!');
});

test('diagnostics A starts immediately without videos and B waits before opening both videos', () => {
    const storage = new Map();
    const a = openEdition(storage, '?test=A');
    a.module.onRuntimeInitialized();
    assert.equal(a.page.started, true);
    assert.equal(a.page.timer, undefined);
    assert.equal(JSON.stringify(a.page.layout).includes('"type":"video"'), false);

    const b = openEdition(storage, '?test=B');
    b.module._trex_welcome_diagnostics = () => assert.fail('This probe arms another animation delay');
    b.module.onRuntimeInitialized();
    assert.equal(b.page.started, undefined);
    assert.equal(b.page.timer.ms, 10000);
    b.page.timer.callback();
    assert.equal(b.page.started, true);
    assert.equal(b.page.layout, undefined);
    assert.match(openEdition(storage, '?test=A').elements.details.textContent, /Test A · main 0 s · videos off/);
    assert.match(openEdition(storage, '?test=B').elements.details.textContent, /Test B · main 10 s · videos on/);
});

test('diagnostics samples allocator and live source frames with both welcome videos removed', () => {
    const storage = new Map();
    const {page, module, elements} = openEdition(storage);
    const stats = new Uint32Array(5);
    page.HEAPU8 = new Uint8Array(stats.buffer);
    module._trex_welcome_diagnostics = () => 4;
    assert.equal(page.interval.ms, 50);
    stats.set([32 << 20, 8 << 20, 0, 0], 1);
    module.onRuntimeInitialized();
    assert.equal(module.noInitialRun, true);
    assert.equal(page.started, undefined);
    assert.equal(page.timer.ms, 10000);
    assert.equal(JSON.stringify(page.layout).includes('"type":"video"'), false);
    assert.ok(JSON.stringify(page.layout).includes('Welcome'));
    assert.match(elements.counter.textContent, /2 video widgets removed/);
    page.timer.callback();
    assert.equal(page.started, true);
    stats.set([40 << 20, 4 << 20, 2, 7372800], 1);
    page.interval.callback();
    assert.match(elements.counter.textContent, /2 source buffers · 7.03 MiB/);
    const report = openEdition(storage).elements.details.textContent;
    assert.match(report, /32.00 \| 8.00 \| 0 \| 0.00 \| before main/);
    assert.match(report, /40.00 \| 4.00 \| 2 \| 7.03 \| main started/);
});

test('diagnostics retains thread and heap stacks and drops released allocations from live totals', () => {
    const storage = new Map();
    const {page} = openEdition(storage);
    Object.assign(page, {
        ENVIRONMENT_IS_PTHREAD: false, trexRecord: page.record, _pthread_self: () => 1,
        ___pthread_create_js: () => 0, invokeEntryPoint() {},
        PThread: {pthreads: {}, unusedWorkers: [], returnWorkerToPool() {}},
        wasmMemory: {buffer: {byteLength: 1024}},
        _emscripten_resize_heap(size) { page.wasmMemory.buffer.byteLength = size; return 1; }
    });
    page.performance.timeOrigin = 0;
    page.traceRuntime('test', 0);
    page.___pthread_create_js(12, 0, 34, 0);
    page.invokeEntryPoint(34, 0);
    page.trexAllocation(0, 100, 1048576, 0);
    page._emscripten_resize_heap(2097152);
    page.trexAllocation(3, 200, 524288, 100);
    page.interval.callback();
    const report = () => openEdition(storage).elements.details.textContent;
    assert.match(report(), /largest 10\)\n0.50 MiB\nError/);
    page.trexAllocation(4, 200, 0, 0);
    page.trexThreadExit();
    page.PThread.returnWorkerToPool({pthread_ptr: 12});
    page.interval.callback();
    const saved = report();
    assert.match(saved, /largest 10\)\n\nLast/);
    assert.match(saved, /pthread create 12 entry=34 parent=1\nError/);
    assert.match(saved, /heap growth request 2097152 from 1024\nError/);
    assert.match(saved, /pthread exit 1/);
    assert.match(saved, /worker recycled 12/);
});

test('diagnostics shows the last startup stage before loading TRex again', async () => {
    const storage = new Map();
    const first = openEdition(storage);
    first.module.onRuntimeInitialized();
    assert.match(first.elements.counter.textContent, /missing memory probe/);
    first.module.printErr('Worker stopped');

    const restored = openEdition(storage);
    assert.deepEqual(restored.scripts, []);
    assert.equal(restored.elements.report.hidden, false);
    assert.match(restored.elements.details.textContent, /Runtime initialized/);
    assert.match(restored.elements.details.textContent, /Wasm memory 2000 MiB/);
    assert.match(restored.elements.details.textContent, /Worker stopped/);
    assert.match(restored.elements.details.textContent, /No error/);
    assert.match(restored.elements.details.textContent, /frames with draws/);
    restored.elements.retry.onclick();
    await new Promise(setImmediate);
    assert.deepEqual(restored.scripts, ['trex.js']);
    assert.match(restored.elements.counter.textContent, /Wasm 2000 MiB/);
});

test('the first exception remains readable after an abort and reload', () => {
    const storage = new Map();
    const first = openEdition(storage);
    first.events.error({error: {toString: () => 'Wasm allocation failed', stack: 'initialize@trex.js:12'}});
    first.module.onAbort('stopped');
    first.events.pagehide();
    assert.equal(first.elements.report.hidden, false);
    assert.match(first.elements.details.textContent, /Wasm allocation failed/);
    const restored = openEdition(storage);
    assert.match(restored.elements.details.textContent, /Error reported/);
    assert.match(restored.elements.details.textContent, /Wasm allocation failed/);
    assert.match(restored.elements.details.textContent, /initialize@trex.js:12/);
});
