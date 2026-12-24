#include <commons.pc.h>
#include <emscripten/emscripten.h>
#include <emscripten/threading.h>
#include <python/PythonWrapper.h>

namespace {

enum class Status : int { idle, running, passed, failed };
std::atomic<Status> identity_cpu_status{Status::idle};

void check_identity_cpu() {
    Python::schedule(Python::pack([] {
        Python::execute("import runpy\nrunpy.run_module('webgpu_identity', init_globals={'BENCHMARK_DEVICE': 'cpu'})");
    })).get();
}

std::atomic<Status> identity_status{Status::idle};
std::atomic<Status> detection_status{Status::idle};
std::atomic<Status> unavailable_status{Status::idle};

void check_identity() {
    Python::schedule(Python::pack([] {
        Python::execute("import runpy\nrunpy.run_module('webgpu_identity')");
    })).get();
}

void check_detection() {
    Python::schedule(Python::pack([] {
        Python::execute("import runpy\nrunpy.run_module('webgpu_detection')");
    })).get();
}

void check_unavailable() {
    Python::schedule(Python::pack([] {
        Python::execute("import runpy\nrunpy.run_module('webgpu_unavailable')");
    })).get();
}

int start_test(std::atomic<Status>& status, const char* name, void (*test)()) {
    if (not emscripten_is_main_runtime_thread() || status.load() == Status::running)
        return 0;

    status.store(Status::running);
    try {
        std::thread([&status, name, test] {
            try {
                test();
                status.store(Status::passed);
            } catch (const std::exception& error) {
                std::fprintf(stderr, "TRex WebGPU %s test: %s\n", name, error.what());
                status.store(Status::failed);
            }
        }).detach();
    } catch (const std::exception& error) {
        std::fprintf(stderr, "TRex WebGPU %s test: %s\n", name, error.what());
        status.store(Status::failed);
        return 0;
    }
    return 1;
}

} // namespace

extern "C" EMSCRIPTEN_KEEPALIVE int trex_webgpu_identity_cpu_status() {
    return static_cast<int>(identity_cpu_status.load());
}

extern "C" EMSCRIPTEN_KEEPALIVE int trex_webgpu_identity_cpu_test() {
    return start_test(identity_cpu_status, "identity CPU baseline", check_identity_cpu);
}

extern "C" EMSCRIPTEN_KEEPALIVE int trex_webgpu_identity_status() {
    return static_cast<int>(identity_status.load());
}

extern "C" EMSCRIPTEN_KEEPALIVE int trex_webgpu_identity_test() {
    return start_test(identity_status, "identity", check_identity);
}

extern "C" EMSCRIPTEN_KEEPALIVE int trex_webgpu_detection_status() {
    return static_cast<int>(detection_status.load());
}

extern "C" EMSCRIPTEN_KEEPALIVE int trex_webgpu_detection_test() {
    return start_test(detection_status, "detection", check_detection);
}

extern "C" EMSCRIPTEN_KEEPALIVE int trex_webgpu_unavailable_status() {
    return static_cast<int>(unavailable_status.load());
}

extern "C" EMSCRIPTEN_KEEPALIVE int trex_webgpu_unavailable_test() {
    return start_test(unavailable_status, "unavailable adapter", check_unavailable);
}
