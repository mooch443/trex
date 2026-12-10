#!/usr/bin/env bash
# Guided TRex browser build for macOS and Linux (including WSL).
set -eo pipefail
cd "$(dirname "$0")/../.."
root=$PWD
work="$root/Application/tmp/webui-python"
sdk="$root/Application/tmp/webui-emsdk"
profile=
reset=false
serve=false
install=false
for arg in "$@"; do
    case "$arg" in
        standard|python) profile=$arg ;;
        --yes) ;; # Accepted for existing invocations.
        --reset) reset=true ;;
        --serve) serve=true ;;
        --install) install=true ;;
        --help|-h)
            cat <<'HELP'
Run Application/web/build.sh from a TRex checkout.
Choose standard for the browser tracker or python for the experimental CPU ML build.
Builds continue automatically. Press Ctrl-C to interrupt and launch again to resume.
--reset archives the selected build and its dependencies in Application/tmp and starts fresh.
The SDK and codecs are shared by both profiles.
The build installs a copyable site into Application/tmp/<build>/install/web.
--install refreshes that site from an existing build. --serve refreshes and serves it.
Set TREX_WEB_YOLO_SAMPLE to an absolute MP4 path to replace videos/clip-0000.mp4.
Set it to an empty value to remove the sample from a subsequent build.
Build prerequisites: Bash, git, Python 3 with venv and pip, curl, a native C/C++ toolchain,
make, pkg-config, rsync, tar, CMake 3.31 or newer, and Ninja. Activate the trex environment
if it supplies these tools. On Windows use a Linux shell and toolchain through WSL.
HELP
            exit ;;
        *) echo "Unknown option: $arg (see --help)" >&2; exit 2 ;;
    esac
done
if [[ -z "$profile" ]]; then
    profile=standard
    if [[ -f "$work/progress/profile" ]]; then read -r profile < "$work/progress/profile"; fi

fi
case "$profile" in
    standard) build="$root/Application/tmp/webui-build" ;;
    python) build="$root/Application/tmp/webui-python-build" ;;
    *) echo "Expected standard or python." >&2; exit 2 ;;
esac
mkdir -p "$root/Application/tmp"
if $reset; then
    if $serve || $install; then echo "--reset requires a build." >&2; exit 2; fi
    backup=$(mktemp -d "$root/Application/tmp/webui-reset.XXXXXX")
    paths=("$build" "$sdk" "$root/Application/tmp/webui-codecs")
    if [[ "$profile" == python ]]; then paths+=("$work"); fi
    for path in "${paths[@]}"; do
        if [[ -e "$path" ]]; then mv "$path" "$backup/"; fi
    done
    echo "Previous build saved in $backup"
fi
mkdir -p "$work/progress"
printf '%s\n' "$profile" > "$work/progress/profile"
trap 'echo "Paused. Re-run Application/web/build.sh to continue."; exit 130' INT
activate_sdk() {
    # The SDK launcher otherwise tries the Python executable from a previous SDK.
    unset EMSDK_PYTHON EMSDK_NODE EM_CONFIG EM_CACHE
    source "$sdk/emsdk_env.sh"
}
site="$build/install/web"
install_site() {
    cmake --install "$build" --component trex-web --prefix "$site"
    echo "Bundle: $site"
}
if $install || $serve; then
    [[ -s "$build/web/trex.wasm" && -s "$build/web/trex.js" && -s "$build/web/trex.data" ]] || {
        echo "Build $profile first with Application/web/build.sh $profile." >&2; exit 1; }
    install_site
    if ! $serve; then exit; fi
fi
if $serve; then
    [[ -s "$site/trex.wasm" && -s "$site/trex.js" && -s "$site/trex.data" ]] || {
        echo "Build $profile first with Application/web/build.sh $profile." >&2; exit 1; }
    activate_sdk
    echo "Open http://127.0.0.1:${PORT:-8173}/index.html in your browser. Ctrl-C stops the server."
    exec emrun --no-browser --hostname 127.0.0.1 --port "${PORT:-8173}" "$site/index.html"
fi
for tool in git python3 curl make pkg-config rsync tar cmake ninja; do
    command -v "$tool" >/dev/null || { echo "Missing $tool. See Application/web/build.sh --help." >&2; exit 1; }
done
has_step_outputs() {
    local id=$1 artifact=$2
    [[ -s "$artifact" ]] || return 1
    case "$id" in
        sdk-*) [[ -x "$sdk/upstream/emscripten/emcc" ]] &&
            grep -Fxq '"7.0.4"' "$sdk/upstream/emscripten/emscripten-version.txt" ;;
        codecs-*) local libdir=${artifact%/*}
            [[ -s "$libdir/libavcodec.a" && -s "$libdir/libswscale.a" &&
               -s "$libdir/libavutil.a" && -s "$libdir/libx264.a" ]] &&
                grep -q -- '-fPIC' "$root/Application/tmp/webui-codecs/ffmpeg/ffbuild/config.mak" ;;
        host-*) [[ -x "$work/host/python" || -x "$work/host/python.exe" ]] ;;
        cpython-*) [[ -s "$work/install/python/include/python3.11/Python.h" &&
                      -s "$work/install/python/lib/libffi.a" &&
                      -s "$work/install/python/lib/python3.11/encodings/__init__.py" ]] ;;
        detector-*) [[ -s "$work/install/python/lib/python3.11/lib-dynload/_lzma.cpython-311-wasm32-emscripten.so" &&
                        -s "$work/install/python/lib/python3.11/site-packages/torchvision/_C.cpython-311-wasm32-emscripten.so" ]] ;;
        requests-*) local packages_dir=${artifact%/requests/__init__.py}
            [[ -f "$packages_dir/urllib3/__init__.py" && -f "$packages_dir/charset_normalizer/__init__.py" &&
               -f "$packages_dir/idna/__init__.py" && -f "$packages_dir/certifi/cacert.pem" ]] ;;
        python-extras-*) [[ -s "${artifact%/dill/__init__.py}/tqdm/__init__.py" ]] ;;
        torch-*) [[ -s "$work/install/python/lib/python3.11/site-packages/torchgen/__init__.py" ]] ;;
        numpy-*) [[ -s "$work/install/python/lib/python3.11/site-packages/numpy/core/include/numpy/arrayobject.h" ]] ;;
        trex-*) [[ -s "$build/web/trex.wasm" && -s "$build/web/trex.data" ]] ;;
    esac
}
step() {
    local id=$1 label=$2 artifact=$3
    shift 3
    if [[ "$id" != trex-* && ! -e "$work/progress/$id.running" ]] && has_step_outputs "$id" "$artifact"; then
        echo "[done] $label"; return
    fi
    echo; echo "[next] $label"
    touch "$work/progress/$id.running"
    echo "Log: $work/progress/$id.log"
    (set -e; "$@") 2>&1 | tee "$work/progress/$id.log"
    has_step_outputs "$id" "$artifact" || { echo "Expected build output missing: $artifact" >&2; exit 1; }
    mv -f "$work/progress/$id.running" "$work/progress/$id.done"
}
install_sdk() {
    unset EMSDK_PYTHON EMSDK_NODE EM_CONFIG EM_CACHE
    if [[ ! -d "$sdk/.git" ]]; then git clone https://github.com/emscripten-core/emsdk.git "$sdk"; fi
    git -C "$sdk" checkout 85ff651509646e1a318dcaf2a2abec4489c2be37
    "$sdk/emsdk" install 7.0.4
    "$sdk/emsdk" activate 7.0.4
}
build_trex() {
    local flags=(-DTREX_WEB_PYTHON_ROOT=)
    local prefix=
    if [[ "$profile" == python ]]; then
        prefix="$work/install/python"
        local host="$work/host/python"
        if [[ $(uname -s) == Darwin ]]; then host="$host.exe"; fi
        flags=("-DTREX_WEB_PYTHON_ROOT=$prefix" "-DPython_EXECUTABLE=$host"
               "-DPython_INCLUDE_DIR=$prefix/include/python3.11" "-DPython_LIBRARY=$prefix/lib/libpython3.11.a")
    fi
    if [[ ! -f Application/src/commons/CMakeLists.txt ]]; then
        git submodule update --init --recursive -- Application/src/commons
    fi
    # Ninja regenerates the project when its CMake inputs change.
    local cache="$build/CMakeCache.txt"
    local sample_changed=false
    if [[ ${TREX_WEB_YOLO_SAMPLE+x} ]]; then
        flags+=("-DTREX_WEB_YOLO_SAMPLE=$TREX_WEB_YOLO_SAMPLE")
        if ! grep -Fxq "TREX_WEB_YOLO_SAMPLE:FILEPATH=$TREX_WEB_YOLO_SAMPLE" "$cache" 2>/dev/null; then
            sample_changed=true
        fi
    fi
    if $sample_changed || [[ ! -f "$build/build.ninja" ]] ||
       ! grep -Fxq "CMAKE_HOME_DIRECTORY:INTERNAL=$root/Application" "$cache" ||
       ! grep -Fxq "CMAKE_BUILD_TYPE:STRING=Release" "$cache" ||
       ! grep -Fxq "TREX_WEB_PYTHON_ROOT:PATH=$prefix" "$cache"; then
        emcmake cmake -S Application -B "$build" -G Ninja -DCMAKE_BUILD_TYPE=Release \
            "-DCOMMONS_EXAMPLE_FONTS=$root/Application/src/fonts" "${flags[@]}"
    fi
    cmake --build "$build" -j"${JOBS:-6}" --target trex
}
echo "TRex browser build • $profile • temporary files stay in Application/tmp"
step sdk-7.0.4 "Install and activate Emscripten 7.0.4" "$sdk/.emscripten" install_sdk
activate_sdk
step codecs-pic-7.0.4 "Build x264 and FFmpeg for Wasm" "$root/Application/tmp/webui-codecs/install/lib/libavformat.a" bash Application/web/build-codecs.sh
if [[ "$profile" == python ]]; then
    step host-3.11.14 "Build the native Python 3.11 generators" "$work/tools/bin/cython" bash Application/web/build-python.sh host
    step cpython-3.11.14 "Build embedded Wasm CPython" "$work/install/python/lib/libpython3.11.a" bash Application/web/build-python.sh cpython
    step numpy-1.26.4 "Cross-build NumPy" "$work/install/python/lib/python3.11/site-packages/numpy/core/_multiarray_umath.cpython-311-wasm32-emscripten.so" bash Application/web/build-python.sh numpy
    step pillow-11.3.0 "Build Pillow for the detector" "$work/install/python/lib/python3.11/site-packages/PIL/_imaging.cpython-311-wasm32-emscripten.so" bash Application/web/build-python.sh pillow
    step torch-2.7.1 "Cross-build CPU PyTorch and its CPython extension" "$work/install/python/lib/python3.11/site-packages/torch/_C.cpython-311-wasm32-emscripten.so" bash Application/web/build-python.sh torch
    step detector-8.4.104 "Build torchvision CPU operators and install Ultralytics" "$work/install/python/lib/python3.11/site-packages/ultralytics/__init__.py" bash Application/web/build-python.sh detector
    packages="$work/install/python/lib/python3.11/site-packages"
    step requests-2.32.5 "Install browser model download dependencies" "$packages/requests/__init__.py" \
        "$work/tools/bin/python" -m pip install --target "$packages" --no-compile --only-binary=:all: \
        --platform any --python-version 3.11 --implementation py --abi none \
        'requests==2.32.5' 'urllib3==2.6.3' 'charset-normalizer==3.4.4' 'idna==3.11' 'certifi==2026.1.4'
    step python-extras-dill-0.4.0-tqdm-4.67.1 "Install dill and tqdm for embedded Python" "$packages/dill/__init__.py" \
        "$work/tools/bin/python" -m pip install --target "$packages" --no-deps --no-compile --only-binary=:all: \
        --platform any --python-version 3.11 --implementation py --abi none \
        'dill==0.4.0' 'tqdm==4.67.1'
    for patchfile in Application/web/patches/{urllib3-wasm,model-download}.patch; do
        if ! patch -sfR --dry-run -d "$packages" -p1 < "$patchfile"; then
            patch -sf -d "$packages" -p1 < "$patchfile"
        fi
    done
    # Ultralytics imports its training classes when loading a detection checkpoint.
    # Load matplotlib only when the trainer actually plots its labels.
    if ! patch -sfR --dry-run -d "$packages" -p1 < Application/web/patches/ultralytics-wasm.patch; then
        patch -sf -d "$packages" -p1 < Application/web/patches/ultralytics-wasm.patch
    fi
fi
step "trex-$profile" "Configure, compile and package TRex" "$build/web/trex.js" build_trex
install_site
echo "Serve it with Application/web/build.sh $profile --serve"
