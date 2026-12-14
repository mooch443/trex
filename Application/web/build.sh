#!/usr/bin/env bash
# Guided TRex browser build for macOS and Linux (including WSL).
set -eo pipefail
build_started=$SECONDS
cd "$(dirname "$0")/../.."
root=$PWD
work="$root/Application/tmp/webui-python"
sdk="$root/Application/tmp/webui-emsdk"
codecs_cache="$root/Application/tmp/webui-codecs"
browser_content_cache="$root/Application/tmp/webui-browser-content"
profile=all
reset=false
serve=false
install=false
em_flags=
static_site_packages=
webgpu_smoke_test=OFF
use_webgpu=
while [[ $# -gt 0 ]]; do
    arg=$1
    case "$arg" in
        all|standard|python) profile=$arg ;;
        --yes) ;; # Accepted for existing invocations.
        --reset) reset=true ;;
        --serve) serve=true ;;
        --install) install=true ;;
        --static-site-packages) static_site_packages=ON ;;
        --dynamic-site-packages) static_site_packages=OFF ;;
        --webgpu-smoke-test) webgpu_smoke_test=ON ;;
        --webgpu) use_webgpu=ON ;;
        --no-webgpu) use_webgpu=OFF ;;
        --em-flags)
            if [[ $# -lt 2 ]]; then echo "--em-flags requires a quoted list of linker flags." >&2; exit 2; fi
            em_flags=$2
            shift ;;
        --em-flags=*) em_flags=${arg#*=} ;;
        --help|-h)
            cat <<'HELP'
Run Application/web/build.sh from a TRex checkout.
The default builds both editions. Use standard or python for a single edition.
Builds continue automatically. Press Ctrl-C to interrupt and launch again to resume.
--reset archives the selected build and its dependencies in Application/tmp and starts fresh.
The Emscripten SDK and prebuilt codecs are shared by both editions.
Set TREX_WEB_CODECS_SDK to use an already extracted codec bundle.
WebGPU builds use the checksum-pinned SDK release by default.
Set TREX_WEB_RUNTIME_SOURCE to a runtime checkout to build from source.
TREX_WEB_PYTHON_SDK selects an installed SDK and takes precedence over source builds.
The combined site is installed in Application/tmp/webui-site/install/web.
--install refreshes that site from an existing build. --serve serves it with Cache-Control: no-store.
--em-flags 'FLAGS' appends Emscripten linker flags after the defaults for TRex.
For example: --em-flags '-sGROWABLE_ARRAYBUFFERS=1 -sINITIAL_MEMORY=128MB'
Both editions default to -sGROWABLE_ARRAYBUFFERS=2.
Omit --em-flags on a subsequent build to restore the linker defaults.
The Python edition defaults to statically linked Python extensions and WebGPU.
--static-site-packages and --webgpu select those options explicitly.
--dynamic-site-packages builds the CPU edition with runtime-loaded Python extensions.
--no-webgpu builds static Python with CPU support only.
--webgpu-smoke-test adds the WebGPU compute test to the statically linked Python edition.
Set TREX_WEB_YOLO_SAMPLE to an absolute MP4 path to replace videos/clip-0000.mp4.
Set it to an empty value to remove the sample from a subsequent build.
Build prerequisites: Bash, git, Python 3 with venv and pip, curl, a native C/C++ toolchain,
make, pkg-config, rsync, tar, CMake 3.31 or newer, and Ninja. Activate the trex environment
if it supplies these tools. On Windows use a Linux shell and toolchain through WSL.
HELP
            exit ;;
        *) echo "Unknown option: $arg (see --help)" >&2; exit 2 ;;
    esac
    shift
done
if [[ -n "$em_flags" ]] && { $serve || $install; }; then
    echo "--em-flags requires a build. Run --install or --serve after building." >&2
    exit 2
fi
if [[ "$profile" == standard ]] || $serve || $install; then
    if [[ "$static_site_packages" == ON ]]; then
        echo "--static-site-packages requires building the Python edition." >&2
        exit 2
    fi
    static_site_packages=${static_site_packages:-OFF}
else
    static_site_packages=${static_site_packages:-ON}
fi
use_webgpu=${use_webgpu:-$static_site_packages}
if [[ "$webgpu_smoke_test" == ON || "$use_webgpu" == ON ]] && [[ "$static_site_packages" != ON ]]; then
    echo "--webgpu and --webgpu-smoke-test require --static-site-packages." >&2
    exit 2
fi
if ! $serve && ! $install; then
    case " $em_flags " in
        *" -sGROWABLE_ARRAYBUFFERS="*|*" -s GROWABLE_ARRAYBUFFERS="*) ;;
        *) em_flags="-sGROWABLE_ARRAYBUFFERS=2${em_flags:+ $em_flags}" ;;
    esac
fi
standard_build="$root/Application/tmp/webui-build"
python_build="$root/Application/tmp/webui-python-build"
case "$profile" in
    standard) builds=("$standard_build"); site="$standard_build/install/web" ;;
    python) builds=("$python_build"); site="$python_build/install/web" ;;
    all) builds=("$standard_build" "$python_build"); site="$root/Application/tmp/webui-site/install/web" ;;
esac
mkdir -p "$root/Application/tmp"
if $reset; then
    if $serve || $install; then echo "--reset requires a build." >&2; exit 2; fi
    backup=$(mktemp -d "$root/Application/tmp/webui-reset.XXXXXX")
    paths=("${builds[@]}" "$sdk" "$browser_content_cache")
    if [[ -z "${TREX_WEB_CODECS_SDK:-}" ]]; then paths+=("$codecs_cache"); fi
    if [[ "$profile" != standard ]]; then paths+=("$work"); fi
    if [[ "$profile" == all ]]; then paths+=("${site%/install/web}"); fi
    for path in "${paths[@]}"; do
        if [[ -e "$path" ]]; then mv "$path" "$backup/"; fi
    done
    echo "Previous build saved in $backup"
fi
mkdir -p "$work/progress"
trap 'echo "Paused. Re-run Application/web/build.sh to continue."; exit 130' INT
activate_sdk() {
    # The SDK launcher otherwise tries the Python executable from a previous SDK.
    unset EMSDK_PYTHON EMSDK_NODE EM_CONFIG EM_CACHE
    source "$sdk/emsdk_env.sh"
}
check_edition() {
    local build=$1 edition=$2
    if [[ -e "$work/progress/trex-$edition.running" ]]; then
        echo "The $edition build is unfinished. Resume it with Application/web/build.sh $edition before installing." >&2
        return 1
    fi
    if [[ ! -s "$build/web/trex.wasm" || ! -s "$build/web/trex.js" || ! -s "$build/web/trex.data" ]]; then
        echo "Build $edition first with Application/web/build.sh $edition." >&2
        return 1
    fi
}
install_edition() {
    local build=$1 destination=$2 edition=$3
    cmake --install "$build" --component trex-web --prefix "$destination"
    cmake -E rm -f "$destination/vi-diagnostics.js"
    if [[ "$edition" == python ]] && grep -Fxq 'TREX_WEB_YOLO_SAMPLE:FILEPATH=' "$build/CMakeCache.txt"; then
        cmake -E rm -f "$destination/assets/videos/clip-0000.mp4" "$destination/assets/videos/clip-0000.settings"
    fi
    if [[ ! -s "$destination/index.html" ]]; then
        echo "Rebuild $edition to generate its web install rules." >&2
        return 1
    fi
    if [[ "$edition" == python ]] && grep -Fxq 'EMSCRIPTEN_STATIC_SITE_PACKAGES:BOOL=ON' "$build/CMakeCache.txt"; then
        # A previous dynamic install may have left its separately downloaded archive here.
        cmake -E rm -f "$destination/python-packages.zip"
    fi
}
install_site() {
    if [[ "$profile" == all ]]; then
        check_edition "$standard_build" standard
        check_edition "$python_build" python
        install_edition "$standard_build" "$site/standard" standard
        install_edition "$python_build" "$site/python" python
        cp Application/web/launch.html "$site/index.html"
        cp "$site/standard/.htaccess" "$site/.htaccess"
    else
        check_edition "${builds[0]}" "$profile"
        install_edition "${builds[0]}" "$site" "$profile"
    fi
}
if $install || $serve; then
    install_site
    echo "Bundle: $site"
    if ! $serve; then exit; fi
fi
has_step_outputs() {
    local id=$1 artifact=$2
    [[ -s "$artifact" ]] || return 1
    case "$id" in
        sdk-*) [[ -x "$sdk/upstream/emscripten/emcc" ]] &&
            grep -Fxq '"7.0.4"' "$sdk/upstream/emscripten/emscripten-version.txt" ;;
        trex-*) [[ -s "${artifact%/*}/trex.wasm" && -s "${artifact%/*}/trex.data" ]] ;;
    esac
}
step() {
    local id=$1 label=$2 artifact=$3
    shift 3
    local done_file="$work/progress/$id.done" cached=true
    case "$id" in
        trex-*) cached=false ;;
    esac
    if $cached && [[ ! -e "$work/progress/$id.running" ]] && has_step_outputs "$id" "$artifact"; then
        echo "[done] $label"; return
    fi
    echo; echo "[next] $label"
    touch "$work/progress/$id.running"
    echo "Log: $work/progress/$id.log"
    (set -e; "$@") 2>&1 | tee "$work/progress/$id.log"
    has_step_outputs "$id" "$artifact" || { echo "Expected build output missing: $artifact" >&2; exit 1; }
    mv -f "$work/progress/$id.running" "$done_file"
}
install_sdk() {
    unset EMSDK_PYTHON EMSDK_NODE EM_CONFIG EM_CACHE
    if [[ ! -d "$sdk/.git" ]]; then git clone https://github.com/emscripten-core/emsdk.git "$sdk"; fi
    git -C "$sdk" checkout 85ff651509646e1a318dcaf2a2abec4489c2be37
    "$sdk/emsdk" install 7.0.4
    "$sdk/emsdk" activate 7.0.4
}
check_codecs_sdk() {
    local prefix=$1 library
    for library in avcodec avformat avutil swresample swscale x264; do
        if [[ ! -s "$prefix/lib/lib$library.a" ]]; then
            echo "Codec SDK is missing $prefix/lib/lib$library.a." >&2
            return 1
        fi
    done
    if [[ ! -f "$prefix/include/libavcodec/avcodec.h" || ! -f "$prefix/include/x264.h" ||
          ! -f "$prefix/lib/pkgconfig/libavcodec.pc" || ! -f "$prefix/lib/pkgconfig/x264.pc" ]]; then
        echo "Codec SDK is missing headers or pkg-config files in $prefix." >&2
        return 1
    fi
}
fetch_sdk() (
    local repo=$1 tag=$2 name=$3 digest=$4 cache=$5 marker=$6
    local release="$cache/$tag" cached=true stage
    local archive="$release/$name.tar.gz" prefix="$release/$name"
    [[ -s "$archive" && $(shasum -a 256 < "$archive") == "$digest  -" ]] || cached=false
    if ! $cached || [[ ! -f "$prefix/$marker" ]]; then
        mkdir -p "$release"
        stage=$(mktemp -d "$release/stage.XXXXXX")
        trap 'rm -rf "$stage"' EXIT
        if ! $cached; then
            curl --fail --location --retry 3 \
                "https://github.com/mooch443/$repo/releases/download/$tag/$name.tar.gz" -o "$stage/$name.tar.gz"
            printf '%s  %s\n' "$digest" "$stage/$name.tar.gz" | shasum -a 256 -c - >&2
            mv -f "$stage/$name.tar.gz" "$archive"
        fi
        if [[ ! -f "$prefix/$marker" ]]; then
            tar -xzf "$archive" -C "$stage"
            if [[ ! -f "$stage/$name/$marker" ]]; then
                echo "SDK archive is missing $name/$marker." >&2
                return 1
            fi
            mv "$stage/$name" "$release/"
        fi
    fi
    printf '%s\n' "$prefix"
)
if $serve; then
    read -r browser_content_tag browser_content_sha256 < Application/src/commons/common/misc/emscripten/browser-content.lock
    browser_content_sdk=$(set -e; fetch_sdk wasm-torch-runtime "$browser_content_tag" wasm-browser-content \
        "$browser_content_sha256" "$browser_content_cache" serve.py)
    activate_sdk
    unset _PYTHON_SYSCONFIGDATA_NAME
    echo "Open http://127.0.0.1:${PORT:-8173}/index.html in your browser. Ctrl-C stops the server."
    exec "${EMSDK_PYTHON:-python3}" -B -E "$browser_content_sdk/serve.py" "$sdk/upstream/emscripten" \
        --no-browser --hostname 127.0.0.1 --port "${PORT:-8173}" "$site/index.html"
fi
for tool in git python3 curl make pkg-config rsync shasum tar cmake ninja; do
    command -v "$tool" >/dev/null || { echo "Missing $tool. See Application/web/build.sh --help." >&2; exit 1; }
done
fetch_codecs_sdk() {
    fetch_sdk wasm-video-codecs v0.1.1 wasm-video-codecs-emscripten-7.0.4 \
        e5ef3729b02ec350b590bef6d1fd60f65bdeabff7469059e548072726e820363 "$codecs_cache" lib/libavcodec.a
}
fetch_runtime_sdk() {
    local edition digest tag=v0.1.0
    if [[ "$use_webgpu" == ON ]]; then
        edition=static-webgpu-external
        tag=v0.1.3
        digest=ac5fd752c1a0867a1a678c368f59dbe6ca2ef2cd287fe1ebeab291e73216ca7a
    elif [[ "$static_site_packages" == ON ]]; then
        edition=static-cpu-external
        digest=70419af15edd324b94f3ce35a052e9b5c62724a3ac14dce8f1795422a6c060d1
    else
        edition=dynamic-cpu-external
        tag=v0.1.1
        digest=17d170b7e5356e55e3c6c53f5b24919a0991ec13e6d39657f11d6b46374786fb
    fi
    fetch_sdk wasm-torch-runtime "$tag" "wasm-torch-runtime-$edition" "$digest" "$work/sdk" manifest.json
}
build_runtime_sdk() (
    set -e
    local source_dir=$1 destination=$2
    local dependencies="$source_dir/work/dependencies"
    local build="$source_dir/work/trex-sdk-build"
    local stamp="$destination/.trex-inputs"
    local inputs dependency_inputs
    # The first digest covers dependency recipes. The second also includes the SDK sources.
    inputs=$(python3 - "$source_dir" <<'PY'
import hashlib
from pathlib import Path
import sys

root = Path(sys.argv[1])
digest = hashlib.sha256()
for group in [("build.sh", "tools", "locks"), ("CMakeLists.txt", "cmake", "include", "src", "python", "LICENSE")]:
    for name in group:
        path = root / name
        for file in sorted(path.rglob("*")) if path.is_dir() else [path]:
            if file.is_file() and "__pycache__" not in file.parts:
                digest.update(file.relative_to(root).as_posix().encode() + b"\0")
                digest.update(hashlib.sha256(file.read_bytes()).digest())
    print(digest.hexdigest())
PY
    )
    if [[ -s "$destination/manifest.json" && -s "$destination/lib/libruntime.a" &&
          -s "$destination/lib/cmake/WasmTorchRuntime/WasmTorchRuntimeConfig.cmake" &&
          -f "$stamp" && "$(cat "$stamp")" == "$inputs" ]]; then
        echo "[done] Local WasmTorchRuntime SDK"
        return
    fi

    export WASM_TORCH_WORK="$dependencies" WTR_BUILD_DIR="$build" WTR_INSTALL_DIR="$destination"
    local options=(--webgpu --yolo --opencv-bindings-only)
    dependency_inputs=${inputs%%$'\n'*}
    if [[ -f "$stamp" && "$(head -1 "$stamp")" == "$dependency_inputs" &&
          -s "$dependencies/torch-build/lib/libtorch_cpu.a" &&
          -s "$dependencies/opencv-bindings/modules/python_bindings_generator/pyopencv_generated_include.h" &&
          -s "$build/CMakeCache.txt" ]]; then
        options+=(--use-built-dependencies)
    fi
    echo "[next] Building WasmTorchRuntime from $source_dir"
    bash "$source_dir/build.sh" "${options[@]}"
    printf '%s\n' "$inputs" > "$stamp"
)
build_trex() {
    local edition=$1 build=$2
    local runtime_sdk=
    local flags=(-DTREX_WEB_PYTHON_SDK=)
    local prefix=
    local static_packages=OFF
    local webgpu_smoke=OFF
    local webgpu=OFF
    if [[ "$edition" == python ]]; then
        static_packages=$static_site_packages
        webgpu_smoke=$webgpu_smoke_test
        webgpu=$use_webgpu
        runtime_sdk=$TREX_WEB_PYTHON_SDK
        prefix=$runtime_sdk
        local host
        host=$(bash "$prefix/share/wasm-torch-runtime/prepare-host-python.sh" "$work")
        flags=("-DTREX_WEB_PYTHON_SDK=$runtime_sdk" "-DPython_EXECUTABLE=$host"
               "-DPython_INCLUDE_DIR=$prefix/include/python3.11" "-DPython_LIBRARY=$prefix/lib/libpython3.11.a")
    fi
    if [[ ! -f Application/src/commons/CMakeLists.txt ]]; then
        git submodule update --init --recursive -- Application/src/commons
    fi
    # Ninja regenerates the project when its CMake inputs change.
    local cache="$build/CMakeCache.txt"
    local sample_changed=false
    if [[ "$edition" == python && ${TREX_WEB_YOLO_SAMPLE+x} ]]; then
        flags+=("-DTREX_WEB_YOLO_SAMPLE=$TREX_WEB_YOLO_SAMPLE")
        if ! grep -Fxq "TREX_WEB_YOLO_SAMPLE:FILEPATH=$TREX_WEB_YOLO_SAMPLE" "$cache" 2>/dev/null; then
            sample_changed=true
        fi
    fi
    if $sample_changed || [[ ! -f "$build/build.ninja" ]] ||
       ! grep -Fxq "CMAKE_HOME_DIRECTORY:INTERNAL=$root/Application" "$cache" ||
       ! grep -Fxq "CMAKE_BUILD_TYPE:STRING=Release" "$cache" ||
       ! grep -Fxq "TREX_WEB_EM_FLAGS:STRING=$em_flags" "$cache" ||
       ! grep -Fxq "EMSCRIPTEN_STATIC_SITE_PACKAGES:BOOL=$static_packages" "$cache" ||
       ! grep -Fxq "TREX_WEBGPU_SMOKE_TEST:BOOL=$webgpu_smoke" "$cache" ||
       ! grep -Fxq "USE_WEBGPU:BOOL=$webgpu" "$cache" ||
       ! grep -Fxq "TREX_WEB_CODECS_SDK:PATH=$codecs_prefix" "$cache" ||
       ! grep -Fxq "TREX_WEB_PYTHON_SDK:PATH=$runtime_sdk" "$cache"; then
        emcmake cmake -S Application -B "$build" -G Ninja -DCMAKE_BUILD_TYPE=Release \
            "-DCOMMONS_EXAMPLE_FONTS=$root/Application/src/fonts" \
            "-DEMSCRIPTEN_STATIC_SITE_PACKAGES:BOOL=$static_packages" \
            "-DTREX_WEBGPU_SMOKE_TEST:BOOL=$webgpu_smoke" \
            "-DUSE_WEBGPU:BOOL=$webgpu" \
            "-DTREX_WEB_CODECS_SDK:PATH=$codecs_prefix" \
            "-DTREX_WEB_EM_FLAGS:STRING=$em_flags" "${flags[@]}"
    fi
    cmake --build "$build" -j"${JOBS:-6}" --target trex
}
echo "TRex browser build • $profile • temporary files stay in Application/tmp"
if [[ -n "${TREX_WEB_CODECS_SDK:-}" ]]; then
    codecs_prefix=$(cd "$TREX_WEB_CODECS_SDK" && pwd -P)
else
    codecs_prefix=$(set -e; fetch_codecs_sdk)
fi
check_codecs_sdk "$codecs_prefix"
step sdk-7.0.4 "Install and activate Emscripten 7.0.4" "$sdk/.emscripten" install_sdk
activate_sdk
# Also check emcc invocations made by nested dependency builds.
export EMCC_CFLAGS="${EMCC_CFLAGS:+$EMCC_CFLAGS }-Werror=cast-function-type-mismatch"
if [[ "$profile" != python ]]; then
    step trex-standard "Configure, compile and package standard TRex" "$standard_build/web/trex.js" build_trex standard "$standard_build"
fi
if [[ "$profile" != standard ]]; then
    if [[ -z "${TREX_WEB_PYTHON_SDK:-}" ]]; then
        if [[ "$use_webgpu" == ON && -n "${TREX_WEB_RUNTIME_SOURCE:-}" ]]; then
            runtime_source=$(cd "$TREX_WEB_RUNTIME_SOURCE" && pwd -P)
            TREX_WEB_PYTHON_SDK="$runtime_source/sdk/trex-webgpu"
            build_runtime_sdk "$runtime_source" "$TREX_WEB_PYTHON_SDK" 2>&1 | tee "$work/progress/trex-runtime.log"
        else
            TREX_WEB_PYTHON_SDK=$(set -e; fetch_runtime_sdk)
        fi
    fi
    step trex-python "Configure, compile and package TRex with Python" "$python_build/web/trex.js" build_trex python "$python_build"
fi
install_site
elapsed=$((SECONDS - build_started))
printf '\nBuild and install completed in %02d:%02d:%02d\n' \
    "$((elapsed / 3600))" "$((elapsed / 60 % 60))" "$((elapsed % 60))"
if [[ "$profile" == all ]]; then
    printf 'Combined site: %s\nStandard package: %s/standard\nPython package: %s/python\n' \
        "$site" "$site" "$site"
else
    printf '%s package: %s\n' "$profile" "$site"
fi
echo "Serve it with Application/web/build.sh $profile --serve"
