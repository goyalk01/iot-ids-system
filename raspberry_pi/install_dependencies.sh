#!/usr/bin/env bash
# Raspberry Pi lightweight installer for IoT IDS
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
VENV_PATH="${PROJECT_ROOT}/.venv"
LIGHTWEIGHT_MODE=1
INSTALL_SNORT=1
INSTALL_TEST_TOOLS=0

while [[ $# -gt 0 ]]; do
    case "$1" in
        --full)
            LIGHTWEIGHT_MODE=0
            INSTALL_TEST_TOOLS=1
            ;;
        --no-snort)
            INSTALL_SNORT=0
            ;;
        *)
            echo "Unknown option: $1" >&2
            exit 1
            ;;
    esac
    shift
done

if command -v sudo >/dev/null 2>&1; then
    SUDO="sudo"
else
    SUDO=""
fi
TARGET_USER="${SUDO_USER:-${USER}}"

echo "========================================"
echo "IoT IDS Raspberry Pi Installer"
echo "Project root: ${PROJECT_ROOT}"
echo "Mode: $([[ ${LIGHTWEIGHT_MODE} -eq 1 ]] && echo lightweight || echo full)"
echo "========================================"

if [[ ! -f "${PROJECT_ROOT}/requirements.txt" ]]; then
    echo "ERROR: requirements.txt not found under ${PROJECT_ROOT}" >&2
    exit 1
fi

echo "[1/6] Updating apt package index"
export DEBIAN_FRONTEND=noninteractive
${SUDO} apt-get update -y

echo "[2/6] Installing system packages"
BASE_PACKAGES=(
    python3
    python3-pip
    python3-venv
    python3-dev
    git
    curl
    ca-certificates
    build-essential
    libffi-dev
    libssl-dev
    libpcap-dev
    tcpdump
    tshark
)
${SUDO} apt-get install -y "${BASE_PACKAGES[@]}"

if [[ ${INSTALL_SNORT} -eq 1 ]]; then
    echo "[3/6] Installing Snort (optional runtime component)"
    if ! ${SUDO} apt-get install -y snort; then
        echo "WARN: snort package not available; IDS can still run in simulated mode"
    fi
else
    echo "[3/6] Skipping Snort installation (--no-snort)"
fi

if [[ ${LIGHTWEIGHT_MODE} -eq 0 && ${INSTALL_TEST_TOOLS} -eq 1 ]]; then
    echo "[4/6] Installing optional test tools"
    ${SUDO} apt-get install -y hping3 nmap hydra || true
else
    echo "[4/6] Skipping heavy/test tools (lightweight mode)"
fi

echo "[5/6] Creating/refreshing Python virtual environment"
python3 -m venv "${VENV_PATH}"
"${VENV_PATH}/bin/python" -m pip install --upgrade pip setuptools wheel
"${VENV_PATH}/bin/python" -m pip install -r "${PROJECT_ROOT}/requirements.txt"

echo "[6/6] Setting capture permissions for current user"
if getent group wireshark >/dev/null 2>&1; then
    ${SUDO} usermod -a -G wireshark "${TARGET_USER}" || true
fi
if command -v setcap >/dev/null 2>&1; then
    DUMPCAP_BIN="$(command -v dumpcap || true)"
    if [[ -n "${DUMPCAP_BIN}" ]]; then
        ${SUDO} setcap cap_net_raw,cap_net_admin=eip "${DUMPCAP_BIN}" || true
    fi
fi

echo
echo "Installation complete."
echo "Next steps:"
echo "  1) Optional logout/login to refresh wireshark group permissions"
echo "  2) Run: bash raspberry_pi/run_ids.sh --simulate"
echo "  3) For live capture: bash raspberry_pi/run_ids.sh --live --interface eth0"
