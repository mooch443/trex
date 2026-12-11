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
