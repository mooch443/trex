// The app directory stores writable recent items.
Module.preRun = Module.preRun || [];
Module.preRun.push(function () {
    if (typeof ENVIRONMENT_IS_PTHREAD !== 'undefined' && ENVIRONMENT_IS_PTHREAD) return;
    addRunDependency('trex-workspace');
    FS.mkdir('/app');
    // Keep virtual paths stable while storing each edition's workspace separately.
    const getDB = IDBFS.getDB;
    IDBFS.getDB = (name, callback) =>
        getDB(name === '/app' ? Module.trexWorkspace : name, callback);
    // Packaged links belong to the current bundle and are recreated at startup.
    const storeLocalEntry = IDBFS.storeLocalEntry;
    IDBFS.storeLocalEntry = (path, entry, callback) => {
        if (FS.isLink(entry.mode) && entry.link.startsWith('/assets/')) {
            callback(null);
        } else {
            storeLocalEntry(path, entry, callback);
        }
    };
    FS.mount(IDBFS, {autoPersist: true}, '/app');
    FS.syncfs(true, function (error) {
        if (error) {
            console.warn('Could not restore the browser workspace:', error);
            FS.unmount('/app');
        }
        removeRunDependency('trex-workspace');
    });
});

const trexRuntimeInitialized = Module.onRuntimeInitialized;
Module.onRuntimeInitialized = function () {
    // Both the IndexedDB restore and the bundled asset download have finished.
    const content = Module['mountWebContent']({
        mountpoint: '/content', workspace: '/app/.content', cache: '/tmp/trex-content', url: './assets/',
        alias: path => /^\/assets\/gfx\/menu_[^/]+\.mov$/.test(path) ? path.slice('/assets'.length) : null
    });
    FS.mkdirTree('/content/videos');
    content.seed('/app/.trex_recent_files', '/recent-samples.json');
    FS.symlink('/content/videos', '/videos');
    FS.chdir('/app');
    for (const asset of FS.readdir('/assets')) {
        if (asset === '.' || asset === '..') continue;
        const path = '/app/' + asset;
        if (!FS.analyzePath(path, true).exists) FS.symlink('/assets/' + asset, path);
    }
    trexRuntimeInitialized?.();
};
