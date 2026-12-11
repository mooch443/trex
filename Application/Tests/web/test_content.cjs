// Run with node --test Application/Tests/web/test_content.cjs after building the web edition.
// TREX_WEB_GLUE can select the generated trex.js from a different edition.
const {test} = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');

const app = path.resolve(__dirname, '../..');
const glue = fs.readFileSync(process.env.TREX_WEB_GLUE || path.join(app, 'tmp/webui-python-build/web/trex.js'), 'utf8');
const location = new URL('https://example.test/editions/python/');
const access = {stat: 0, read: 1, list: 2, create: 3, localSource: 4, mkdir: 7};

// Load the edition's actual FS, MEMFS and PROXYFS. Leave the C++ application and
// its worker pool stopped. The registry callbacks below record each network request.
function workspace(fetch, setup) {
    const memory = new WebAssembly.Memory({initial: 1, maximum: 2, shared: true});
    memory.toResizableBuffer ??= () => memory.buffer;
    const wasm = Object.create(WebAssembly);
    wasm.Memory = class { constructor() { return memory; } };
    const module = {instantiateWasm() {}, getPreloadedPackage() { return new ArrayBuffer(0); }};
    const context = vm.createContext({
        Module: module, WebAssembly: wasm, location, window: {location, encodeURIComponent},
        self: {location}, document: {baseURI: location.href}, navigator: {}, performance, console,
        Worker: class {}, crypto: globalThis.crypto, URL, AbortController, setTimeout, clearTimeout,
        setInterval, clearInterval, Uint8Array, TextDecoder, TextEncoder
    });
    vm.runInContext(glue, context);
    // The test host emits ordinary directory indexes containing only relative anchors.
    context.DOMParser = class {
        parseFromString(html) {
            return {querySelectorAll: () => [...html.matchAll(/<a href="([^"]+)">/g)]
                .map(([, href]) => ({getAttribute: () => href}))};
        }
    };
    const active = new Map();
    const requests = [];
    let id = 0;
    context.stringToNewUTF8 = s => s;
    context._free = () => {};
    module._commons_download_begin = url => { active.set(++id, {url, size: 0, downloaded: 0}); return id; };
    module._commons_download_progress = (id, size, downloaded) => Object.assign(active.get(id), {size, downloaded});
    module._commons_download_end = id => assert(active.delete(id));
    context.fetch = async (url, options) => {
        assert.equal(options.redirect, 'manual');
        assert(url.startsWith(new URL('assets/', location).href));
        requests.push([options.method, url]);
        return fetch(url, options);
    };
    const FS = context.FS;
    FS.mkdir('/app');
    const mount = setup ? setup(context) : module.mountWebContent({
        mountpoint: '/content', workspace: '/app/local', cache: '/tmp/downloads', url: './assets/'
    });
    async function prepare(path, operation, owner) {
        const key = mount.resolve(path, -100, operation);
        if (!key) return 0;
        return mount.immediate(key, operation) ?? mount.prepare(key, operation, owner);
    }
    return {FS, mount, prepare, requests, active, module};
}

const read = (FS, path) => new TextDecoder().decode(FS.readFile(path));
const write = (FS, path, text) => FS.writeFile(path, new TextEncoder().encode(text));

test('TRex restores its Recent Items and opens legacy paths through the configured mount', async () => {
    const {FS, prepare, requests} = workspace(() => new Response('movie'), context => {
        const {FS, Module} = context;
        FS.mkdirTree('/assets/gfx');
        write(FS, '/app/.trex_recent_files', 'saved list');
        Module.onRuntimeInitialized = undefined;
        vm.runInContext('(function () {' + fs.readFileSync(path.join(app, 'web/workspace.js'), 'utf8') + '})()', context);
        Module.onRuntimeInitialized();
        return Module.commonsWebContent;
    });
    assert.equal(await prepare('/app/.trex_recent_files', access.read), 0);
    assert.equal(read(FS, '/app/.trex_recent_files'), 'saved list');
    assert.equal(requests.length, 0);
    for (const [name, asset] of [['/videos/fish.pv', 'videos/fish.pv'], ['/app/gfx/menu_winter.mov', 'gfx/menu_winter.mov']]) {
        assert.equal(await prepare(name, access.read), 0);
        assert.equal(read(FS, name), 'movie');
        assert.equal(requests.at(-1)[1], new URL('assets/' + asset, location).href);
    }
});

test('bundled Python scripts and their bytecode are available in the workspace', () => {
    const cache = 'trex_init.cpython-311.pyc';
    const {FS} = workspace(() => assert.fail('unexpected Python asset request'), context => {
        const {FS, Module} = context;
        FS.mkdirTree('/assets/__pycache__');
        write(FS, '/assets/trex_init.py', 'startup source');
        write(FS, '/assets/__pycache__/' + cache, 'bundled bytecode');
        Module.onRuntimeInitialized = undefined;

        vm.runInContext('(function () {' + fs.readFileSync(path.join(app, 'web/workspace.js'), 'utf8') + '})()', context);
        Module.onRuntimeInitialized();
        return Module.commonsWebContent;
    });

    assert.equal(read(FS, '/app/trex_init.py'), 'startup source');
    assert.equal(read(FS, '/app/__pycache__/' + cache), 'bundled bytecode');
});

test('newly saved checkpoints reopen from the browser workspace without a host lookup', async () => {
    const {FS, prepare, requests} = workspace(() => assert.fail('unexpected checkpoint request'));

    const checkpoint = '/content/clip_weights_dict.pth';
    assert.equal(await prepare(checkpoint, access.create), 0);
    write(FS, checkpoint, 'saved weights');
    assert.equal(await prepare(checkpoint, access.stat), 0);
    assert.equal(await prepare(checkpoint, access.read), 0);
    assert.equal(read(FS, checkpoint), 'saved weights');

    const graph = '/content/clip_weights_model.pt2';
    assert.equal(await prepare(graph, access.create), 0);
    write(FS, graph, 'exported graph');
    assert.equal(await prepare(graph, access.stat), 0);
    assert.equal(await prepare(graph, access.read), 0);
    assert.equal(read(FS, graph), 'exported graph');

    assert.deepEqual(requests, []);
});

test('IDBFS saves tracking outputs and restores local overrides without fetching them', async () => {
    const saved = new Map();
    let writes = 0;
    let idb;
    const restore = context => {
        const {FS, Module, IDBFS} = context;
        idb = IDBFS;
        IDBFS.queuePersist = () => { ++writes; };
        FS.mount(IDBFS, {autoPersist: true}, '/app');
        for (const [path, entry] of saved)
            IDBFS.storeLocalEntry(path, entry, err => assert.ifError(err));
        return Module.mountWebContent({
            mountpoint: '/content', workspace: '/app/local', cache: '/tmp/downloads', url: './assets/'
        });
    };
    const host = (url, {method}) => new Response(method === 'HEAD' ? null :
        url.endsWith('/') ? '<a href="fish.pv">fish</a><a href="fish.settings">settings</a>' : 'hosted');
    let page = workspace(host, restore);
    await page.prepare('/content/fish.pv', access.read);
    assert.equal(read(page.FS, '/content/fish.pv'), 'hosted');
    assert.equal(page.FS.analyzePath('/app/local/fish.pv').exists, false);
    writes = 0;
    write(page.FS, '/content/fish.settings', 'local settings');
    write(page.FS, '/content/fish.results', 'tracking results');
    assert(writes > 0);
    for (const path of ['/app/local', '/app/local/fish.settings', '/app/local/fish.results']) {
        idb.loadLocalEntry(path, (err, entry) => {
            assert.ifError(err);
            saved.set(path, structuredClone(entry));
        });
    }

    page = workspace(host, restore);
    assert.equal(await page.prepare('/content/fish.settings', access.read), 0);
    assert.equal(read(page.FS, '/content/fish.settings'), 'local settings');
    assert.equal(page.requests.length, 0);
    await page.prepare('/content', access.list);
    assert.deepEqual([...page.FS.readdir('/content')].sort(), ['.', '..', 'fish.pv', 'fish.results', 'fish.settings']);
    page.FS.unlink('/content/fish.settings');
    await page.prepare('/content/fish.settings', access.read);
    assert.equal(read(page.FS, '/content/fish.settings'), 'hosted');
});
