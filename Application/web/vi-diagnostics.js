// Loaded only for a Python edition opened with ?trace-vi or ?trace-detection.
(() => {
    if (typeof document === 'undefined') {
        function report(error) {
            const text = error?.stack ? String(error) + '\n' + error.stack : String(error);
            self.postMessage({trexVIError: text.slice(0, 16384)});
        }
        self.addEventListener('error', event => report(event.error || event.message));
        self.addEventListener('unhandledrejection', event => report(event.reason));
        importScripts('trex.js');
        if (typeof ENV !== 'undefined' && !new URLSearchParams(location.search).has('trace-detection')) {
            ENV.TREX_DEBUG_TRAIN = '1';
        }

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

    const params = new URLSearchParams(location.search);
    const detection = params.has('trace-detection');
    const mode = detection ? (params.has('cpu') ? 'detection (CPU)' : 'detection') : 'VI';
    const key = `trex-${mode.toLowerCase()}-report:` + new URL('.', document.baseURI).pathname;
    const status = document.getElementById('status');
    let recent = '';
    let workerError = '';
    let lastCompile = '';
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
            status.replaceChildren(`Previous ${mode} diagnostic run `, retry, report);
            return;
        }
        save(`${mode} diagnostic run started`);
        if (detection && globalThis.navigator?.userAgent) save(navigator.userAgent);
    } catch (error) {
        Module.onAbort(`Cannot save the ${mode} diagnostic report: ${error}`);
        return;
    }

    const diagnosticWorker = document.currentScript.src;
    const loader = new URL('trex.js', document.baseURI).href;
    window.Worker = class extends Worker {
        constructor(url, options) {
            const trace = options?.name === 'em-pthread' && new URL(url, document.baseURI).href === loader;
            super(trace ? diagnosticWorker + (detection ? '?trace-detection' : '') : url, options);
            if (trace) this.addEventListener('message', ({data}) => {
                if (!workerError && typeof data?.trexVIError === 'string') {
                    workerError = lastCompile + '\nWorker exception\n' + data.trexVIError;
                    save('Worker reported an exception');
                }
            });
        }
    };
    (Module.preRun ||= []).push(() => {
        if (!detection) ENV.TREX_DEBUG_TRAIN = '1';
        const directory = '/tmp/trex-vi';
        FS.mkdirTree(directory);
        FS.writeFile(directory + '/sitecustomize.py', `import os
import sys

def report_compile(event, args):
    if event == "compile":
        caller = sys._getframe().f_back
        location = f" from {caller.f_code.co_filename}:{caller.f_lineno}" if caller else ""
        os.write(2, f"[trex-compile] {args[1]}{location}\\n".encode("utf-8", "backslashreplace"))

sys.addaudithook(report_compile)
`);
        ENV.PYTHONPATH = ENV.PYTHONPATH ? ENV.PYTHONPATH + ':' + directory : directory;
    });
    Module.print = line => {
        console.log(line);
        if (/\[py\]|\[DBG\]/.test(line) || (detection && /\[detector\]|meta_build/.test(line))) {
            save(String(line).slice(0, 2048));
        }
    };
    Module.printErr = line => {
        if (typeof line === 'string' && line.startsWith('[trex-compile] ')) {
            lastCompile = '\nLast Python compile: ' + line.slice(15, 2063) + '\n';
            if (detection && /(?:bbx_saved_model|trex_yolo|trex_rfdetr|trex_detection_model)\.py\b/.test(line)) {
                save(lastCompile.trim());
            }
            return;
        }
        console.error(line);
        save(String(line).slice(0, 2048));
    };
    const script = document.createElement('script');
    script.src = loader;
    script.onerror = () => Module.onAbort('Could not load ' + loader);
    document.head.appendChild(script);
})();
