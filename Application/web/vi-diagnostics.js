// Loaded only for a Python edition opened with ?trace-vi.
(() => {
    if (typeof document === 'undefined') {
        function report(error) {
            const text = error?.stack ? String(error) + '\n' + error.stack : String(error);
            self.postMessage({trexVIError: text.slice(0, 16384)});
        }
        self.addEventListener('error', event => report(event.error || event.message));
        self.addEventListener('unhandledrejection', event => report(event.reason));
        importScripts('trex.js');
        if (typeof ENV !== 'undefined') ENV.TREX_DEBUG_TRAIN = '1';

        // The release loader catches exceptions from this entry point and reports a crashed pthread.
        // Send the original stack while it is still available in the worker.
        if (typeof invokeEntryPoint === 'function') {
            const enter = invokeEntryPoint;
            invokeEntryPoint = function (...args) {
                try { return enter(...args); }
                catch (error) {
                    if (error !== 'unwind') report(error);
                    throw error;
                }
            };
        }
        return;
    }

    const key = 'trex-vi-report:' + new URL('.', document.baseURI).pathname;
    const status = document.getElementById('status');
    let recent = '';
    let workerError = '';
    function save(message) {
        recent = (recent + new Date().toISOString() + ' ' + message + '\n').slice(-16384);
        localStorage.setItem(key, recent + workerError);
    }
    try {
        const previous = localStorage.getItem(key);
        if (previous) {
            const report = document.createElement('pre');
            report.style.whiteSpace = 'pre-wrap';
            report.style.overflowWrap = 'anywhere';
            report.textContent = previous;
            const retry = document.createElement('button');
            retry.textContent = 'Clear report and start a new run';
            retry.onclick = () => { localStorage.removeItem(key); location.reload(); };
            status.replaceChildren('Previous VI diagnostic run ', retry, report);
            return;
        }
        save('VI diagnostic run started');
    } catch (error) {
        Module.onAbort('Cannot save a VI diagnostic report in this browser: ' + error);
        return;
    }

    const diagnosticWorker = document.currentScript.src;
    const loader = new URL('trex.js', document.baseURI).href;
    window.Worker = class extends Worker {
        constructor(url, options) {
            const trace = options?.name === 'em-pthread' && new URL(url, document.baseURI).href === loader;
            super(trace ? diagnosticWorker : url, options);
            if (trace) this.addEventListener('message', ({data}) => {
                if (!workerError && typeof data?.trexVIError === 'string') {
                    workerError = '\nWorker exception\n' + data.trexVIError;
                    save('Worker reported an exception');
                }
            });
        }
    };
    (Module.preRun ||= []).push(() => { if (typeof ENV !== 'undefined') ENV.TREX_DEBUG_TRAIN = '1'; });
    Module.print = line => {
        console.log(line);
        if (/\[py\]|\[DBG\]/.test(line)) save(String(line).slice(0, 2048));
    };
    Module.printErr = line => { console.error(line); save(String(line).slice(0, 2048)); };
    const script = document.createElement('script');
    script.src = loader;
    script.onerror = () => Module.onAbort('Could not load ' + loader);
    document.head.appendChild(script);
})();
