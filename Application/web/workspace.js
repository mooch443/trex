// The app directory stores writable recent items.
Module.preRun = Module.preRun || [];
Module.preRun.push(function () {
    if (typeof ENVIRONMENT_IS_PTHREAD !== 'undefined' && ENVIRONMENT_IS_PTHREAD) return;
    addRunDependency('trex-workspace');
    FS.mkdir('/app');
    FS.mount(IDBFS, {autoPersist: true}, '/app');
    FS.syncfs(true, function (error) {
        if (error) {
            console.warn('Could not restore the browser workspace:', error);
            FS.unmount('/app');
        }
        const recent = '/app/.trex_recent_files';
        if (!FS.analyzePath(recent).exists) {
            FS.writeFile(recent, JSON.stringify({
                modified: 0,
                entries: [{
                    name: '/videos/test', filename: 'test', output_dir: '/videos',
                    output_prefix: '', created: 0, modified: 0,
                    settings: {source: '/videos/test.pv', settings_file: '/videos/test.settings'}
                }]
            }));
        }
        FS.chdir('/app');
        removeRunDependency('trex-workspace');
    });
});

const trexRuntimeInitialized = Module.onRuntimeInitialized;
Module.onRuntimeInitialized = function () {
    for (const asset of FS.readdir('/assets')) {
        if (asset === '.' || asset === '..') continue;
        const path = '/app/' + asset;
        if (!FS.analyzePath(path, true).exists) FS.symlink('/assets/' + asset, path);
    }
    trexRuntimeInitialized?.();
};
