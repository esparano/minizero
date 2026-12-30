#!/bin/bash
set -euo pipefail

# Native (non-Docker) conda + LibTorch + CUDA build wrapper for MiniZero.
# Defaults to an isolated C++ deps prefix (Boost 1.85 + CUDA 13.0 nvcc/headers)
# and uses the active/configured Python environment's PyTorch + pybind11 read-only.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

GAME_TYPE="${1:-galcon}"
BUILD_TYPE="${2:-release}"

DEPS="${MINIZERO_DEPS_PREFIX:-/home/evan/miniconda3/envs/minizero_deps}"
if [[ -n "${MINIZERO_PYTHON:-}" ]]; then
    PY="${MINIZERO_PYTHON}"
elif [[ -x "/home/evan/miniconda3/envs/lightzero/bin/python3" ]]; then
    PY="/home/evan/miniconda3/envs/lightzero/bin/python3"
else
    PY="$(command -v python3)"
fi
PY_BIN_DIR="$(dirname "${PY}")"
SITE="$("${PY}" -c 'import torch, pathlib; print(pathlib.Path(torch.__file__).resolve().parent.parent)')"
TORCH_CMAKE="$("${PY}" -c 'import torch; print(torch.utils.cmake_prefix_path)')"
PYBIND_CMAKE="$("${PY}" -c 'import pybind11; print(pybind11.get_cmake_dir())')"

# Clean Linux-only PATH so CMake avoids slow WSL /mnt/c scans
export PATH="${DEPS}/bin:${PY_BIN_DIR}:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
export CUDA_HOME="${DEPS}"
export CUDA_PATH="${DEPS}"
export CUDAToolkit_ROOT="${DEPS}"

RPATH_PARTS=(
    "${DEPS}/lib"
    "${DEPS}/targets/x86_64-linux/lib"
    "${SITE}/torch/lib"
    "${SITE}/nvidia/cu13/lib"
    "${SITE}/nvidia/cudnn/lib"
    "${SITE}/nvidia/cusparselt/lib"
    "${SITE}/nvidia/nccl/lib"
    "${SITE}/nvidia/nvshmem/lib"
)

# Optional ONNX Runtime C++ SDK auto-detection (CMakeLists.txt adds ONNXRUNTIME_LIB_DIR to RPATH once when enabled)
DETECTED_ORT=""
if [[ -n "${ONNXRUNTIME_DIR:-}" ]]; then
    if [[ -f "${ONNXRUNTIME_DIR}/include/onnxruntime_cxx_api.h" && -f "${ONNXRUNTIME_DIR}/lib/libonnxruntime.so" ]]; then
        DETECTED_ORT="${ONNXRUNTIME_DIR}"
    fi
elif [[ -f "${HOME}/.local/onnxruntime/include/onnxruntime_cxx_api.h" && -f "${HOME}/.local/onnxruntime/lib/libonnxruntime.so" ]]; then
    DETECTED_ORT="${HOME}/.local/onnxruntime"
fi

RPATHS="$(IFS=:; echo "${RPATH_PARTS[*]}")"

EXTRA_ARGS=(
    "-DCMAKE_PREFIX_PATH=${TORCH_CMAKE};${PYBIND_CMAKE};${DEPS};${DEPS}/targets/x86_64-linux"
    "-DPython_EXECUTABLE=${PY}"
    "-DCUDA_TOOLKIT_ROOT_DIR=${DEPS}"
    "-DCUDAToolkit_ROOT=${DEPS}"
    "-DCUDA_TOOLKIT_INCLUDE=${DEPS}/targets/x86_64-linux/include"
    "-DCUDA_INCLUDE_DIRS=${DEPS}/targets/x86_64-linux/include"
    "-DCMAKE_CUDA_COMPILER=${DEPS}/bin/nvcc"
    "-DCMAKE_CUDA_HOST_COMPILER=${DEPS}/bin/x86_64-conda-linux-gnu-g++"
    "-DCMAKE_BUILD_RPATH=${RPATHS}"
)
if [[ -n "${DETECTED_ORT}" ]]; then
    EXTRA_ARGS+=("-DONNXRUNTIME_DIR=${DETECTED_ORT}")
fi

if [[ -n "${GALCON_BOT_ARENA_DIR:-}" ]]; then
    EXTRA_ARGS+=("-DGALCON_BOT_ARENA_DIR=${GALCON_BOT_ARENA_DIR}")
else
    DETECTED_GBA="$("${PY}" -c 'import galcon_bot_arena, pathlib; print(pathlib.Path(galcon_bot_arena.__file__).resolve().parent.parent)' 2>/dev/null || true)"
    if [[ -n "${DETECTED_GBA}" && -f "${DETECTED_GBA}/galcon_bot_arena/sim/sim_core.cpp" ]]; then
        EXTRA_ARGS+=("-DGALCON_BOT_ARENA_DIR=${DETECTED_GBA}")
    fi
fi

export BUILD_JOBS="${BUILD_JOBS:-4}"
export CMAKE_EXTRA_ARGS="${EXTRA_ARGS[*]} ${CMAKE_EXTRA_ARGS:-}"

cd "${REPO_ROOT}"
exec ./scripts/build.sh "${GAME_TYPE}" "${BUILD_TYPE}"
