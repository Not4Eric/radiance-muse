#!/usr/bin/env bash
# Build the Muse-only engine and copy what serving needs into a folder.
#   ./package-muse.sh [DEST]       default DEST: ~/opt/radiance-muse
# GPU_TARGET=gfx1201 (RX 9070 XT) and JOBS (default: all cores) can be set in the environment.
# The kernels take a lot of memory to compile: with 16 GB of RAM, try JOBS=4.
set -euo pipefail
cd "$(dirname "$(realpath "$0")")"
dest=${1:-$HOME/opt/radiance-muse}
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=RelWithDebInfo -DRAD_GPU_TARGETS="${GPU_TARGET:-gfx1201}" \
  -DRAD_HIP_VOPD_REPEATABLE=ON -DRAD_R4D_MUSE_ONLY=ON
cmake --build build --parallel "${JOBS:-$(nproc)}"
mkdir -p "$dest/bin" "$dest/radiance_home/architectures" "$dest/radiance_home/kernels"
cp build/bin/radiance "$dest/bin/"
cp build/radiance_home/architectures/museglimmer.so "$dest/radiance_home/architectures/"
for lib in libr4d libgeneric spechub; do cp "build/radiance_home/kernels/$lib.so" "$dest/radiance_home/kernels/"; done
echo "Engine copied to $dest"
