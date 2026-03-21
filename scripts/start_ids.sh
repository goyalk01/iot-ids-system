#!/usr/bin/env bash
# ============================================================
# start_ids.sh – Launch the IoT Intrusion Detection System
# ============================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"

cd "$PROJECT_DIR"

# Defaults
INTERFACE="${IDS_INTERFACE:-eth0}"
MODE="live"
ATTACK="normal"
API_FLAG=""
DEBUG_FLAG=""

usage() {
    echo "Usage: $0 [OPTIONS]"
    echo ""
    echo "Options:"
    echo "  --interface, -i IFACE   Network interface (default: eth0)"
    echo "  --simulate              Use simulated traffic"
    echo "  --attack TYPE           Attack type: normal|syn_flood|ping_flood|ssh_brute"
    echo "  --api                   Start REST API server"
    echo "  --debug                 Enable debug logging"
    echo "  --help, -h              Show this help"
    exit 0
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --interface|-i) INTERFACE="$2"; shift 2 ;;
        --simulate)     MODE="simulate"; shift ;;
        --attack)       ATTACK="$2"; shift 2 ;;
        --api)          API_FLAG="--api"; shift ;;
        --debug)        DEBUG_FLAG="--debug"; shift ;;
        --help|-h)      usage ;;
        *)              echo "Unknown option: $1"; usage ;;
    esac
done

echo "========================================"
echo "  IoT Intrusion Detection System"
echo "========================================"
echo "  Interface : $INTERFACE"
echo "  Mode      : $MODE"
echo "  Attack    : $ATTACK"
echo "  API       : ${API_FLAG:-disabled}"
echo "========================================"

# Activate virtual environment if present
if [[ -d "$PROJECT_DIR/venv" ]]; then
    source "$PROJECT_DIR/venv/bin/activate"
fi

if [[ "$MODE" == "simulate" ]]; then
    python main.py --simulate --attack "$ATTACK" ${API_FLAG:+"$API_FLAG"} ${DEBUG_FLAG:+"$DEBUG_FLAG"}
else
    # Live capture requires root on Linux
    if [[ "$(uname)" == "Linux" ]] && [[ $EUID -ne 0 ]]; then
        echo "[!] Live capture requires root. Re-running with sudo..."
        exec sudo python main.py --interface "$INTERFACE" ${API_FLAG:+"$API_FLAG"} ${DEBUG_FLAG:+"$DEBUG_FLAG"}
    else
        python main.py --interface "$INTERFACE" ${API_FLAG:+"$API_FLAG"} ${DEBUG_FLAG:+"$DEBUG_FLAG"}
    fi
fi
