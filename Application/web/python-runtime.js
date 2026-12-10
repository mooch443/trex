// CPython imports extensions from its dedicated pthread. Suspending that
// thread inside dlopen would also unwind through uninstrumented extensions.
addToLibrary({
    _dlopen_js__async: true,
    _dlopen_js: (handle) => {
        if (ENVIRONMENT_IS_PTHREAD) return dlopenInternal(handle, {loadAsync: false});
        return Asyncify.handleAsync(() => dlopenInternal(handle, {loadAsync: true}));
    },

    // Extension constructors can call signatures absent from the main
    // executable before Emscripten has registered the extension's exports.
    $dynCallLegacy: (signature, pointer, args) => {
        const wrapper = dynCalls[signature.replace(/p/g, 'i')];
        if (wrapper) return wrapper(pointer, ...args);
        return getWasmTableEntry(pointer)(...args);
    },
});
