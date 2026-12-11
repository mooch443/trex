#!/usr/bin/env bash
# Run from the repository root with Emscripten 7.0.4 active.
set -euo pipefail
work="$PWD/Application/tmp/webui-codecs"
prefix="$work/install"
signature_flag=-Werror=cast-function-type-mismatch
mkdir -p "$work"
if [[ ! -d "$work/x264" ]]; then
    git clone https://github.com/mirror/x264.git "$work/x264"
fi
git -C "$work/x264" checkout baee400fa9ced6f5481a728138fed6e867b0ff7f
if [[ ! -d "$work/ffmpeg" ]]; then
    git clone --depth 1 --branch n7.1.2 https://github.com/FFmpeg/FFmpeg.git "$work/ffmpeg"
fi
(
    cd "$work/x264"
    if [[ -f config.mak ]] && ! grep -Fq -- "$signature_flag" config.mak; then
        emmake make clean
    fi
    emconfigure ./configure --host=wasm32-unknown-linux --prefix="$prefix" \
        --enable-static --disable-thread --disable-cli --disable-asm --disable-opencl \
        --extra-cflags="-pthread -fPIC $signature_flag" --extra-ldflags=-pthread
    emmake make -j4 install
)
(
    cd "$work/ffmpeg"
    if [[ -f ffbuild/config.mak ]] && ! grep -Fq -- "$signature_flag" ffbuild/config.mak; then
        emmake make clean
    fi
    export EM_PKG_CONFIG_PATH="$prefix/lib/pkgconfig" PKG_CONFIG_LIBDIR="$prefix/lib/pkgconfig" PKG_CONFIG_PATH=
    emconfigure ./configure --prefix="$prefix" --cc=emcc --cxx=em++ --extra-cxxflags="$signature_flag" --ar=emar \
        --ranlib=emranlib --nm=emnm --arch=wasm32 --target-os=none --enable-cross-compile \
        --enable-static --disable-shared --disable-programs --disable-doc --disable-debug \
        --disable-autodetect --disable-network --disable-asm --disable-avdevice --disable-avfilter \
        --enable-pthreads --enable-gpl --enable-libx264 --pkg-config-flags=--static \
        --extra-cflags="-pthread -fPIC $signature_flag" --extra-ldflags=-pthread
    emmake make -j4 install
)
