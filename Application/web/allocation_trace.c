#include <emscripten/emscripten.h>
#include <emscripten/heap.h>
#include <malloc.h>
#include <stdatomic.h>
#include <stdint.h>

// Keep the allocator's own entry points below the hooks. Only diagnostics.html
// enables stack capture, and small allocations never cross the Wasm/JS boundary.
static atomic_bool enabled;
enum { threshold = 256 * 1024 };

EMSCRIPTEN_KEEPALIVE void trex_trace_allocations(void) {
    atomic_store(&enabled, 1);
}

EM_JS(void, trace_allocation, (int op, uintptr_t ptr, size_t size, uintptr_t previous), {
    globalThis['trexAllocation']?.(op, ptr >>> 0, size >>> 0, previous >>> 0);
});

static void* allocated(int op, void* ptr, size_t size) {
    if (size >= threshold && atomic_load_explicit(&enabled, memory_order_relaxed))
        trace_allocation(op, (uintptr_t)ptr, size, 0);
    return ptr;
}

void* malloc(size_t size) {
    return allocated(0, emscripten_builtin_malloc(size), size);
}

void* calloc(size_t count, size_t size) {
    return allocated(1, emscripten_builtin_calloc(count, size), count * size);
}

void* memalign(size_t alignment, size_t size) {
    return allocated(2, emscripten_builtin_memalign(alignment, size), size);
}

void* realloc(void* ptr, size_t size) {
    if (!atomic_load_explicit(&enabled, memory_order_relaxed))
        return emscripten_builtin_realloc(ptr, size);
    const uintptr_t previous = (uintptr_t)ptr;
    const int large = ptr && malloc_usable_size(ptr) >= threshold;
    void* result = emscripten_builtin_realloc(ptr, size);
    if (large || size >= threshold)
        trace_allocation(3, (uintptr_t)result, size, previous);
    return result;
}

void free(void* ptr) {
    if (ptr && atomic_load_explicit(&enabled, memory_order_relaxed)
        && malloc_usable_size(ptr) >= threshold)
        trace_allocation(4, (uintptr_t)ptr, 0, 0);
    emscripten_builtin_free(ptr);
}
