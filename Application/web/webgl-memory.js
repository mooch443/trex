#preprocess
#if SHARED_MEMORY && ALLOW_MEMORY_GROWTH && GROWABLE_ARRAYBUFFERS
(() => {
    let sharedMemory;
    let fixedMemory;
    const fixedViews = new WeakMap();

    function webglView(view) {
        if (!ArrayBuffer.isView(view) || !view.buffer.growable || view.buffer !== wasmMemory?.buffer)
            return view;

        if (sharedMemory !== wasmMemory) {
            sharedMemory = wasmMemory;
            // A second Memory object shares the same bytes and can expose a fixed buffer.
            // WebGL accepts that buffer, including for readback into the Wasm heap.
            fixedMemory = structuredClone(sharedMemory);
            fixedMemory.toFixedLengthBuffer();
        }

        const offset = view.byteOffset;
        const byteLength = view.byteLength;
        const length = view instanceof DataView ? byteLength : byteLength / view.BYTES_PER_ELEMENT;
        let buffer = fixedMemory.buffer;
        if (buffer.byteLength < offset + byteLength) {
            // Refresh the fixed buffer if another worker grew shared memory.
            fixedMemory.grow(0);
            buffer = fixedMemory.buffer;
        }
        const cached = fixedViews.get(view);
        if (cached?.buffer === buffer && cached.length === length)
            return cached.view;

        const fixed = new view.constructor(buffer, offset, length);
        fixedViews.set(view, {buffer, length, view: fixed});
        return fixed;
    }

    const methods = [
        'bufferData', 'bufferSubData', 'getBufferSubData', 'readPixels',
        'texImage2D', 'texSubImage2D', 'texImage3D', 'texSubImage3D',
        'compressedTexImage2D', 'compressedTexSubImage2D',
        'compressedTexImage3D', 'compressedTexSubImage3D',
        'uniformMatrix2fv', 'uniformMatrix3fv', 'uniformMatrix4fv',
        'uniformMatrix2x3fv', 'uniformMatrix3x2fv', 'uniformMatrix2x4fv',
        'uniformMatrix4x2fv', 'uniformMatrix3x4fv', 'uniformMatrix4x3fv',
        'uniform1fv', 'uniform2fv', 'uniform3fv', 'uniform4fv',
        'uniform1iv', 'uniform2iv', 'uniform3iv', 'uniform4iv',
        'uniform1uiv', 'uniform2uiv', 'uniform3uiv', 'uniform4uiv',
        'clearBufferfv', 'clearBufferiv', 'clearBufferuiv',
    ];
    for (const context of [globalThis.WebGLRenderingContext, globalThis.WebGL2RenderingContext]) {
        if (!context) continue;
        for (const method of methods) {
            const descriptor = Object.getOwnPropertyDescriptor(context.prototype, method);
            if (!descriptor) continue;
            const call = descriptor.value;
            Object.defineProperty(context.prototype, method, {
                ...descriptor,
                value(...args) {
                    for (let i = 0; i < args.length; i++) args[i] = webglView(args[i]);
                    return call.apply(this, args);
                },
            });
        }
    }
})();
#endif
