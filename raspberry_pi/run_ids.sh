#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
VENV_PATH="${PROJECT_ROOT}/.venv"

MODE="simulate"
INTERFACE="eth0"
RATE="20"
COUNT="0"
ENABLE_API="1"
REQUIRE_ML="1"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --simulate)
      MODE="simulate"
      shift
      ;;
    --live)
      MODE="live"
      shift
      ;;
    --interface)
      INTERFACE="${2:-eth0}"
      shift 2
      ;;
    --rate)
      RATE="${2:-20}"
      shift 2
      ;;
    --count)
      COUNT="${2:-0}"
      shift 2
      ;;
    --no-api)
      ENABLE_API="0"
      shift
      ;;
    --allow-missing-ml)
      REQUIRE_ML="0"
      shift
      ;;
    *)
      echo "Unknown argument: $1" >&2
      exit 1
      ;;
  esac
done

if [[ ! -x "${VENV_PATH}/bin/python" ]]; then
  echo "ERROR: virtualenv not found at ${VENV_PATH}. Run raspberry_pi/install_dependencies.sh first." >&2
  exit 1
fi

cd "${PROJECT_ROOT}"

CMD=("${VENV_PATH}/bin/python" "main.py")
if [[ "${MODE}" == "simulate" ]]; then
  CMD+=(--simulate --rate "${RATE}" --count "${COUNT}")
else
  CMD+=(--interface "${INTERFACE}")
fi
if [[ "${ENABLE_API}" == "1" ]]; then
  CMD+=(--api)
fi
if [[ "${REQUIRE_ML}" == "1" ]]; then
  CMD+=(--require-ml-detector)
fi

echo "Starting IDS (${MODE}) from ${PROJECT_ROOT}"
echo "Command: ${CMD[*]}"
exec "${CMD[@]}"
