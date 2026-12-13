#!/usr/bin/env bash
set -euo pipefail

deployment_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
build_dir="${QUADRUPED_BUILD_DIR:-${deployment_dir}/build}"
cmake -S "${deployment_dir}/src/rl_sar" -B "${build_dir}" "$@"
cmake --build "${build_dir}" --parallel "${QUADRUPED_BUILD_JOBS:-1}"
