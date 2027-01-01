#!/usr/bin/env bash
# RTAB-Map and our small server for it, in a folder of their own (6 GB, mostly ROS parts it is packaged with; no root, no changes elsewhere).
#   bash robot/mapping/slam/build.sh [folder]        default: ~/.cache/home-robotics/rtabmap, or $HOMEBOT_RTABMAP
set -euo pipefail
src=$(cd "$(dirname "$0")" && pwd)
to=${1:-${HOMEBOT_RTABMAP:-$HOME/.cache/home-robotics/rtabmap}}
mkdir -p "$to"; cd "$to"
export MAMBA_ROOT_PREFIX=$to/mamba
if [ ! -x micromamba ]; then
  curl -fsSL https://github.com/mamba-org/micromamba-releases/releases/latest/download/micromamba-linux-64 -o micromamba
  chmod +x micromamba
fi
[ -d mamba/envs/rtab ] || ./micromamba create -y -q -n rtab -c https://conda.anaconda.org/robostack-jazzy -c https://conda.anaconda.org/conda-forge \
  ros-jazzy-rtabmap cxx-compiler cmake ninja pkg-config
env="$to/mamba/envs/rtab"
./micromamba run -n rtab cmake -S "$src" -B build -G Ninja -DCMAKE_PREFIX_PATH="$env" -DCMAKE_BUILD_RPATH="$env/lib" > build.log 2>&1 || { tail -30 build.log; exit 1; }
./micromamba run -n rtab cmake --build build >> build.log 2>&1 || { tail -40 build.log; exit 1; }
echo "$to/build/rtab_server"
