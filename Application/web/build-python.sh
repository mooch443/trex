#!/usr/bin/env bash
# Dependency stages used by build.sh. Run from the repository root with emsdk active.
set -euo pipefail
work="$PWD/Application/tmp/webui-python"
prefix="$work/install/python"
src="$work/Python-3.11.14"
target="$work/target"
jobs=${JOBS:-6}
host="$work/host/python"
if [[ $(uname -s) == Darwin ]]; then host="$host.exe"; fi
mkdir -p "$work"

source_archive() {
    local url=$1 archive=$2 digest=$3
    if [[ ! -f "$work/$archive" ]]; then
        curl --fail --location --retry 3 --continue-at - "$url" -o "$work/$archive.part"
        mv "$work/$archive.part" "$work/$archive"
    fi
    python3 - "$work/$archive" "$digest" <<'PY'
import hashlib, sys
with open(sys.argv[1], 'rb') as src:
    if hashlib.sha256(src.read()).hexdigest() != sys.argv[2]:
        sys.exit(f'Checksum mismatch: {src.name}')
PY
    if [[ ! -e "$work/$archive.extracted" ]]; then
        tar xf "$work/$archive" -C "$work"
        touch "$work/$archive.extracted"
    fi
}

case "${1:-}" in
host)
    source_archive https://www.python.org/ftp/python/3.11.14/Python-3.11.14.tar.xz Python-3.11.14.tar.xz 8d3ed8ec5c88c1c95f5e558612a725450d2452813ddad5e58fdb1a53b1209b78
    mkdir -p "$work/host"
    (cd "$work/host" && { [[ -f Makefile ]] || "$src/configure" --without-ensurepip; } && make -j"$jobs")
    "$host" -c 'import json, sysconfig; assert sysconfig.get_python_version() == "3.11"'
    if [[ ! -x "$work/tools/bin/python" ]]; then python3 -m venv "$work/tools"; fi
    "$work/tools/bin/python" -m pip install 'Cython==3.0.12' 'packaging==24.2' 'pyyaml==6.0.2' 'typing-extensions==4.12.2' 'setuptools==80.9.0' 'ninja==1.11.1.3'
    ;;
cpython)
    source_archive https://github.com/libffi/libffi/releases/download/v3.4.8/libffi-3.4.8.tar.gz libffi-3.4.8.tar.gz bc9842a18898bfacb0ed1252c4febcc7e78fa139fd27fdc7a3e30d9d9356119b
    mkdir -p "$work/ffi-build"
    (cd "$work/ffi-build"
     if [[ ! -f Makefile ]]; then
         CFLAGS="-O2 -pthread -fPIC" emconfigure "$work/libffi-3.4.8/configure" --host=wasm32-unknown-emscripten --prefix="$work/ffi" --disable-shared --enable-static
     fi
     emmake make -j"$jobs" install)
    mkdir -p "$target/Modules" "$prefix/lib/python3.11/site-packages"
    cat > "$target/Modules/Setup.local" <<SETUP
_multiprocessing _multiprocessing/multiprocessing.c _multiprocessing/semaphore.c
_ctypes _ctypes/_ctypes.c _ctypes/callbacks.c _ctypes/callproc.c _ctypes/stgdict.c _ctypes/cfield.c -I$work/ffi/include -DHAVE_FFI_PREP_CIF_VAR -DHAVE_FFI_PREP_CLOSURE_LOC -DHAVE_FFI_CLOSURE_ALLOC
SETUP
    (cd "$target"
     if [[ ! -f Makefile ]]; then
         CONFIG_SITE="$src/Tools/wasm/config.site-wasm32-emscripten" \
             CFLAGS="-O2 -fPIC -pthread -Wno-error=incompatible-function-pointer-types " \
             emconfigure "$src/configure" --build="$("$src/config.guess")" --host=wasm32-unknown-emscripten \
                 --with-build-python="$host" --prefix=/python --without-ensurepip --disable-test-modules \
                 --enable-wasm-pthreads --enable-wasm-dynamic-linking
     fi
     emmake make -j"$jobs" libpython3.11.a pybuilddir.txt
     emmake make inclinstall DESTDIR="$work/install")
    cp "$work/ffi/lib/libffi.a" "$target/libpython3.11.a" "$target/Modules/_decimal/libmpdec/libmpdec.a" "$target/Modules/expat/libexpat.a" "$prefix/lib/"
    rsync -a --exclude=test --exclude=tests --exclude=__pycache__ --exclude=idlelib --exclude=tkinter "$src/Lib/" "$prefix/lib/python3.11/"
    cp "$target"/build/lib.*/_sysconfigdata_*.py "$prefix/lib/python3.11/"
    ;;
numpy)
    source_archive https://files.pythonhosted.org/packages/source/n/numpy/numpy-1.26.4.tar.gz numpy-1.26.4.tar.gz 2a02aba9ed12e4ac4eb3ea9421c420301a0c6460d9830d74a9df87efa4912010
    export PATH="$work/tools/bin:$PATH"
    mkdir -p "$prefix/lib/pkgconfig"
    sed "s|^prefix=.*|prefix=$prefix|" "$target/Misc/python.pc" > "$prefix/lib/pkgconfig/python-3.11.pc"
    cat > "$work/meson-python" <<WRAPPER
#!/usr/bin/env bash
export _PYTHON_SYSCONFIGDATA_NAME=_sysconfigdata__emscripten_wasm32-emscripten
export PYTHONPATH="$prefix/lib/python3.11"
exec "$host" "\$@"
WRAPPER
    chmod +x "$work/meson-python"
    cat > "$work/numpy-cross.ini" <<CROSS
[binaries]
c = 'emcc'
cpp = 'em++'
ar = 'emar'
strip = 'emstrip'
cython = '$work/tools/bin/cython'
python = '$work/meson-python'
pkgconfig = 'pkg-config'
[host_machine]
system = 'emscripten'
cpu_family = 'wasm32'
cpu = 'wasm32'
endian = 'little'
[properties]
needs_exe_wrapper = true
longdouble_format = 'IEEE_QUAD_LE'
pkg_config_libdir = '$prefix/lib/pkgconfig'
[built-in options]
c_args = ['-pthread', '-fPIC', '-Wno-return-type', '-I$prefix/include/python3.11']
cpp_args = ['-pthread', '-fPIC', '-I$prefix/include/python3.11']
c_link_args = ['-pthread', '-sSIDE_MODULE=1']
cpp_link_args = ['-pthread', '-sSIDE_MODULE=1']
CROSS
    meson="$work/numpy-1.26.4/vendored-meson/meson/meson.py"
    "$work/tools/bin/python" "$meson" setup "$work/numpy-build" "$work/numpy-1.26.4" --prefix="$prefix" \
        --cross-file "$work/numpy-cross.ini" --buildtype=release -Dallow-noblas=true -Dcpu-baseline=none -Dcpu-dispatch=none
    # NumPy's vendored Meson otherwise runs install_name_tool on Wasm binaries
    # when the build host is macOS. Wasm extension modules have no Mach-O rpath.
    "$work/tools/bin/python" - "$work/numpy-1.26.4" <<'PYMESON'
from pathlib import Path
import sys
path = Path(sys.argv[1]) / 'vendored-meson/meson/mesonbuild/scripts/depfixer.py'
text = path.read_text()
old = "if fname.endswith(('.a', '.lib', '.pdb', '.h', '.hpp', '.dll', '.exe')):"
new = old.replace("'.exe'", "'.exe', '-wasm32-emscripten.so'")
if old in text:
    path.write_text(text.replace(old, new))
elif new not in text:
    sys.exit('Unrecognized NumPy Meson rpath handling')
PYMESON
    "$work/tools/bin/ninja" -C "$work/numpy-build" -j"$jobs" install
    ;;
pillow)
    "$work/tools/bin/python" -m pip install 'setuptools==80.9.0'
    source_archive https://files.pythonhosted.org/packages/f3/0d/d0d6dea55cd152ce3d6767bb38a8fc10e33796ba4ba210cbab9354b6d238/pillow-11.3.0.tar.gz pillow-11.3.0.tar.gz 3828ee7586cd0b2091b6209e5ad53e20d0649bbe87164a459d0676e035e8f523
    generators=$("$work/tools/bin/python" -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
    sysroot="$EMSDK/upstream/emscripten/cache/sysroot"
    destination="$prefix/lib/python3.11/site-packages"
    # TRex supplies decoded arrays to Pillow. The PNG reader uses the SDK's zlib.
    options=()
    for feature in jpeg jpeg2000 tiff freetype lcms webp imagequant xcb avif; do
        options+=("--pillow-configuration=$feature=disable")
    done
    (cd "$work/pillow-11.3.0"
     export PYTHONPATH="$prefix/lib/python3.11:$generators" _PYTHON_SYSCONFIGDATA_NAME=_sysconfigdata__emscripten_wasm32-emscripten
     export CC=emcc CXX=em++ LDSHARED="emcc -pthread -sSIDE_MODULE=1" PKG_CONFIG=false
     export CFLAGS="-O2 -pthread -fPIC -I$prefix/include/python3.11 -I$sysroot/include"
     export LDFLAGS="-L$sysroot/lib/wasm32-emscripten/pic"
     "$host" setup.py build_ext --force --build-temp "$work/pillow-build" --build-lib "$work/pillow-build/lib" \
         --pillow-configuration=platform-guessing=disable "${options[@]}"
     rsync -a --exclude='__pycache__' src/PIL/ "$destination/PIL/"
     cp "$work/pillow-build/lib/PIL/"*.so "$destination/PIL/")
    ;;
torch)
    torch_src="$work/pytorch"
    if [[ ! -d "$torch_src/.git" ]]; then
        git clone --branch v2.7.1 --depth 1 https://github.com/pytorch/pytorch.git "$torch_src"
    fi
    [[ $(git -C "$torch_src" rev-parse HEAD) == e2d141dbde55c2a4370fac5165b0561b6af4798b ]] || {
        echo "Expected PyTorch v2.7.1 in $torch_src" >&2; exit 1; }
    # CPU-only Wasm uses musl's assert.h. The CUDA kernel assertion declarations
    # in this release assume the incompatible glibc __assert_fail signature.
    patch="$PWD/Application/web/patches/torch-wasm.patch"
    while read -r path; do
        if ! git -C "$torch_src" apply --include="$path" --reverse --check "$patch" 2>/dev/null; then
            git -C "$torch_src" apply --include="$path" "$patch"
        fi
    done < <(sed -n 's|^+++ b/||p' "$patch")
    git -C "$torch_src" submodule update --init --recursive --depth 1 --jobs "$jobs"
    cmake -S "$torch_src/third_party/protobuf/cmake" -B "$work/protoc-build" -G Ninja \
        -DCMAKE_POLICY_VERSION_MINIMUM=3.5 -DCMAKE_BUILD_TYPE=Release -Dprotobuf_BUILD_TESTS=OFF -Dprotobuf_WITH_ZLIB=OFF
    cmake --build "$work/protoc-build" --target protoc -j"$jobs"
    "$work/tools/bin/python" -m pip install 'jinja2==3.1.6' 'sympy==1.13.3' 'filelock==3.18.0' 'astunparse==1.6.3'
    export PYTHONPATH=$("$work/tools/bin/python" -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
    export PYTORCH_BUILD_VERSION=2.7.1 PYTORCH_BUILD_NUMBER=1
    emcmake cmake -S "$torch_src" -B "$work/torch-build" -G Ninja \
        -DCMAKE_BUILD_TYPE=Release -DCMAKE_POLICY_VERSION_MINIMUM=3.5 -DCMAKE_POLICY_DEFAULT_CMP0190=OLD \
        "-DCMAKE_PROJECT_TOP_LEVEL_INCLUDES=$PWD/Application/web/TorchExtension.cmake" \
        "-DCAFFE2_CUSTOM_PROTOC_EXECUTABLE=$work/protoc-build/protoc" "-DONNX_CUSTOM_PROTOC_EXECUTABLE=$work/protoc-build/protoc" \
        "-DPython_EXECUTABLE=$host" "-DPython_INCLUDE_DIR=$prefix/include/python3.11" \
        "-DPython_LIBRARY=$prefix/lib/libpython3.11.a" "-DPython_NumPy_INCLUDE_DIR=$prefix/lib/python3.11/site-packages/numpy/core/include" \
        -DCMAKE_C_FLAGS="-pthread -fPIC" -DCMAKE_CXX_FLAGS="-pthread -fPIC -fexceptions" \
        -DBUILD_PYTHON=ON -DUSE_NUMPY=ON -DBUILD_SHARED_LIBS=OFF -DBUILD_TEST=OFF -DBUILD_BINARY=OFF \
        -DUSE_CUDA=OFF -DUSE_ROCM=OFF -DUSE_XPU=OFF -DUSE_MPS=OFF -DUSE_DISTRIBUTED=OFF \
        -DUSE_OPENMP=OFF -DUSE_KINETO=OFF -DUSE_MKLDNN=OFF -DUSE_MKL=OFF -DUSE_LAPACK=OFF \
        -DUSE_BLAS=OFF -DUSE_FBGEMM=OFF -DUSE_NNPACK=OFF -DUSE_PYTORCH_QNNPACK=OFF -DUSE_XNNPACK=OFF
    cmake --build "$work/torch-build" --target trex_torch_extension -j"$jobs"
    dest="$prefix/lib/python3.11/site-packages/torch"
    mkdir -p "$dest"
    rsync -am --include='*/' --include='*.py' --exclude='*' "$torch_src/torch/" "$dest/"
    rsync -am --include='*/' --include='*.py' --include='*.yaml' --exclude='*' "$torch_src/torchgen/" "$dest/../torchgen/"
    cp "$work/torch-build/extension/_C.cpython-311-wasm32-emscripten.so" "$dest/"
    ;;
detector)
    source_archive https://github.com/tukaani-project/xz/releases/download/v5.8.1/xz-5.8.1.tar.xz xz-5.8.1.tar.xz 0b54f79df85912504de0b14aec7971e3f964491af1812d83447005807513cd9e
    emcmake cmake -S "$work/xz-5.8.1" -B "$work/xz-build" -G Ninja -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_C_FLAGS="-pthread -fPIC" -DBUILD_SHARED_LIBS=OFF -DBUILD_TESTING=OFF
    cmake --build "$work/xz-build" --target liblzma -j"$jobs"
    mkdir -p "$prefix/lib/python3.11/lib-dynload"
    emcc -O2 -pthread -fPIC -sSIDE_MODULE=1 "-I$prefix/include/python3.11" \
        "-I$src/Include/internal" "-I$work/xz-5.8.1/src/liblzma/api" "$src/Modules/_lzmamodule.c" "$work/xz-build/liblzma.a" \
        -o "$prefix/lib/python3.11/lib-dynload/_lzma.cpython-311-wasm32-emscripten.so"
    vision="$work/torchvision"
    if [[ ! -d "$vision/.git" ]]; then
        git clone --depth 1 --branch v0.22.1 https://github.com/pytorch/vision.git "$vision"
    fi
    [[ $(git -C "$vision" rev-parse HEAD) == 59a3e1f9f78cfe44cb989877cc6f4ea77c8a75ca ]]
    emcmake cmake -S Application/web/torchvision -B "$work/torchvision-build" -G Ninja \
        -DCMAKE_BUILD_TYPE=Release "-DTORCH_SOURCE=$work/pytorch" "-DTORCH_BUILD=$work/torch-build" "-DVISION_SOURCE=$vision"
    cmake --build "$work/torchvision-build" -j"$jobs"
    dest="$prefix/lib/python3.11/site-packages"
    rsync -am --include='*/' --include='*.py' --exclude='*' "$vision/torchvision/" "$dest/torchvision/"
    cp "$work/torchvision-build/_C.cpython-311-wasm32-emscripten.so" "$dest/torchvision/"
    printf '__version__ = "0.22.1"\n' > "$dest/torchvision/version.py"
    for package in torch:2.7.1 torchvision:0.22.1; do
        name=${package%:*}; version=${package#*:}
        mkdir -p "$dest/$name-$version.dist-info"
        printf 'Metadata-Version: 2.1\nName: %s\nVersion: %s\n' "$name" "$version" > "$dest/$name-$version.dist-info/METADATA"
    done
    # PyYAML includes a pure Python loader when its optional C extension is absent.
    generators=$("$work/tools/bin/python" -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
    rsync -am --include='*/' --include='*.py' --exclude='*' "$generators/yaml/" "$dest/yaml/"
    "$work/tools/bin/python" -m pip install --target "$dest" --no-deps --no-compile --only-binary=:all: \
        --platform any --python-version 3.11 --implementation py --abi none \
        'ultralytics==8.4.104' 'typing-extensions==4.12.2' 'filelock==3.18.0' 'sympy==1.13.3' \
        'mpmath==1.3.0' 'networkx==3.4.2' 'fsspec==2025.3.2' 'packaging==24.2' 'jinja2==3.1.6'
    ;;
*) echo "Unknown Python dependency stage: ${1:-}" >&2; exit 2 ;;
esac
