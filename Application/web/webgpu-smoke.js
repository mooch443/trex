if (typeof window !== 'undefined' && typeof URLSearchParams === 'function') {
    const params = new URLSearchParams(location.search);
    if (params.has('webgpu-smoke')) installWebGPUTest('smoke', 'smoke', '_torch_webgpu_');
    if (params.has('webgpu-identity')) installWebGPUTest('identity');
    if (params.has('webgpu-identity-cpu')) installWebGPUTest('identity_cpu', 'identity CPU baseline');
    if (params.has('webgpu-detection')) installWebGPUTest('detection');
    if (params.has('webgpu-unavailable')) installWebGPUTest('unavailable', 'unavailable adapter');
}

function installWebGPUTest(name, labelName = name, prefix = '_trex_webgpu_') {
    const ready = Module['onRuntimeInitialized'];
    Module['onRuntimeInitialized'] = function () {
        ready?.call(this);
        const label = `WebGPU ${labelName} test`;
        const output = document.createElement('output');
        output.style.cssText = 'position:fixed;top:8px;right:8px;z-index:10000;background:#181818;color:white;padding:8px';
        output.textContent = `${label} running`;
        document.body.appendChild(output);
        setTimeout(() => {
            if (!Module[`${prefix}${name}_test`]?.()) {
                output.textContent = `${label} could not start`;
                return;
            }
            const timer = setInterval(() => {
                const status = Module[`${prefix}${name}_status`]();
                if (status === 2 || status === 3) {
                    clearInterval(timer);
                    output.textContent = `${label} ${status === 2 ? 'passed' : 'failed'}`;
                    console.info(`${label} Wasm heap capacity: ${HEAPU8.byteLength} bytes`);
                }
            }, 200);
        }, 0);
    };
}
