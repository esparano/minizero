#!/bin/bash
set -euo pipefail

# One-command local launcher for MiniZero Gumbel AlphaZero training on Galcon.
# Starts zero-server + self-play (sp) worker + optimization (op) worker on one machine,
# with clean trap teardown on Ctrl-C or completion.
#
# Usage:
#   ./scripts/train-galcon.sh <run_name> [end_iteration=200] [cfg=cfg/galcon_gaz.cfg] [gpu=0|cpu] [port=9999] [extra_conf_str]

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

if [[ $# -lt 1 ]]; then
    echo "Usage: $0 <run_name> [end_iteration=200] [cfg=cfg/galcon_gaz.cfg] [gpu=0|cpu] [port=9999] [extra_conf_str]"
    exit 1
fi

RUN_NAME="$1"
END_ITER="${2:-200}"
CFG_FILE="${3:-cfg/galcon_gaz.cfg}"
GPU_ID="${4:-0}"
PORT="${5:-9999}"
EXTRA_CONF="${6:-}"

PY="${MINIZERO_PYTHON:-/home/evan/miniconda3/envs/lightzero/bin/python3}"
PY_BIN_DIR="$(dirname "${PY}")"
export PATH="${PY_BIN_DIR}:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin:/usr/lib/wsl/lib"

SP_BATCH="${SP_BATCH:-32}"
SP_THREADS="${SP_THREADS:-4}"
RESUME="${RESUME:-0}"

CONF_STR="zero_server_port=${PORT}"
if [[ "${RESUME}" == "1" && ":${EXTRA_CONF}:" != *":zero_start_iteration="* ]]; then
    CONF_STR="${CONF_STR}:zero_start_iteration=0"
fi
if [[ -n "${EXTRA_CONF}" ]]; then
    CONF_STR="${CONF_STR}:${EXTRA_CONF}"
fi

cd "${REPO_ROOT}"
if [[ ! -x "build/galcon/minizero_galcon" ]]; then
    echo "build/galcon/minizero_galcon not found; run ./scripts/build-conda.sh galcon release first." >&2
    exit 1
fi

if [[ -d "${RUN_NAME}" && "${RESUME}" != "1" ]]; then
    echo "Error: run directory '${RUN_NAME}' already exists. Set RESUME=1 to continue from the latest checkpoint, or remove it first." >&2
    exit 1
fi

SERVER_ARGS=(galcon "${CFG_FILE}" "${END_ITER}" -n "${RUN_NAME}" -g "${GPU_ID}" -conf_str "${CONF_STR}")
ZERO_SERVER_CONTINUE="${RESUME}" ./scripts/zero-server.sh "${SERVER_ARGS[@]}" &
SERVER_PID=$!

for _ in $(seq 1 120); do
    if ss -tln | grep -q ":${PORT} "; then
        break
    fi
    if ! kill -0 "${SERVER_PID}" 2>/dev/null; then
        echo "zero-server exited before opening port ${PORT}." >&2
        exit 1
    fi
    sleep 0.5
done

./scripts/zero-worker.sh galcon 127.0.0.1 "${PORT}" sp -g "${GPU_ID}" -b "${SP_BATCH}" -c "${SP_THREADS}" > "${RUN_NAME}/sp_worker.log" 2>&1 &
SP_PID=$!
./scripts/zero-worker.sh galcon 127.0.0.1 "${PORT}" op -g "${GPU_ID}" > "${RUN_NAME}/op_worker.log" 2>&1 &
OP_PID=$!

ELO_PID=""
if [[ "${ENABLE_ELO:-0}" == "1" ]]; then
    ELO_GPU="${ELO_GPU:--1}"
    ELO_SIMS="${ELO_SIMS:-50}"
    ELO_MIN_STEP_GAP="${ELO_MIN_STEP_GAP:-3000}"
    ELO_GAMES="${ELO_GAMES:-24}"
    ELO_OPPS="${ELO_OPPS:-4}"
    ELO_POLL="${ELO_POLL:-15}"
    ELO_BENCHMARK_POOL="${ELO_BENCHMARK_POOL:-auto}"
    ELO_ENABLE_SELF_PLAY="${ELO_ENABLE_SELF_PLAY:-0}"
    ELO_EXTRA_ARGS=()
    if [[ "${ELO_ENABLE_SELF_PLAY}" == "1" ]]; then
        ELO_EXTRA_ARGS+=(--enable-self-play-elo)
    fi
    if [[ -n "${ELO_ESTIMATE_ELO:-}" ]]; then
        ELO_EXTRA_ARGS+=(--estimate-elo "${ELO_ESTIMATE_ELO}")
    fi
    PYTHONPATH="${REPO_ROOT}" "${PY}" "${REPO_ROOT}/tools/elo_ladder_galcon.py" \
        --run-dir "${RUN_NAME}" \
        --simulations "${ELO_SIMS}" \
        --gpu "${ELO_GPU}" \
        --benchmark-pool "${ELO_BENCHMARK_POOL}" \
        --min-step-gap "${ELO_MIN_STEP_GAP}" \
        --games-per-opponent "${ELO_GAMES}" \
        --opponents-per-eval "${ELO_OPPS}" \
        --poll-interval "${ELO_POLL}" \
        "${ELO_EXTRA_ARGS[@]}" \
        > "${RUN_NAME}/elo.log" 2>&1 &
    ELO_PID=$!
fi

cleanup() {
    kill ${ELO_PID:+"${ELO_PID}"} "${SP_PID}" "${OP_PID}" "${SERVER_PID}" 2>/dev/null || true
    wait ${ELO_PID:+"${ELO_PID}"} "${SP_PID}" "${OP_PID}" "${SERVER_PID}" 2>/dev/null || true
}
trap cleanup INT TERM EXIT

echo "MiniZero Galcon running: dir=${RUN_NAME} port=${PORT} gpu=${GPU_ID} sp_batch=${SP_BATCH} sp_threads=${SP_THREADS}"
echo "  Training log: ${RUN_NAME}/Training.log"
echo "  Learner log:  ${RUN_NAME}/op.log"
echo "  TensorBoard:  ${RUN_NAME}/tensorboard"
wait "${SERVER_PID}"
