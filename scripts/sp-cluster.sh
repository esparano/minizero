#!/bin/bash
set -euo pipefail

# Convenience launcher for the MiniZero distributed SP Cluster Hub & CLI.
# Usage:
#   ./scripts/sp-cluster.sh hub [--port 8788] [--auto-scale] [--max-vms 4]
#   ./scripts/sp-cluster.sh attach --exp-id my_run --run-dir /path/to/run --port 9994
#   ./scripts/sp-cluster.sh status

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
PY="${MINIZERO_PYTHON:-/home/evan/miniconda3/envs/lightzero/bin/python3}"
PY_BIN_DIR="$(dirname "${PY}")"

export PATH="${PY_BIN_DIR}:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin:/usr/lib/wsl/lib:/home/evan/.local/bin"
export PYTHONPATH="${REPO_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"

cd "${REPO_ROOT}"
exec "${PY}" -m tools.sp_cluster "$@"
