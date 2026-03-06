#!/usr/bin/env bash
# ============================================================
# Raspberry Pi Dependency Installation Script
# ============================================================
# Tested on: Raspberry Pi 4, Raspberry Pi OS (64-bit, Bookworm)
# Run as root: sudo bash install_dependencies.sh
# ============================================================
set -euo pipefail

echo "========================================"
echo "  IoT IDS – Raspberry Pi Setup"
echo "========================================"

# Check we're running as root
if [[ $EUID -ne 0 ]]; then
    echo "Error: This script must be run as root (sudo)." >&2
    exit 1
fi

# System update
echo "[1/7] Updating system packages …"
apt-get update -y
apt-get upgrade -y

# Essential build tools
echo "[2/7] Installing build essentials …"
apt-get install -y \
    build-essential \
    python3 \
    python3-pip \
    python3-venv \
    python3-dev \
    git \
    curl \
    wget \
    libffi-dev \
    libssl-dev \
    libbz2-dev \
    libsqlite3-dev

# Network tools
echo "[3/7] Installing network capture tools …"
apt-get install -y \
    tcpdump \
    tshark \
    libpcap-dev \
    net-tools \
    nmap

# Snort
echo "[4/7] Installing Snort …"
apt-get install -y snort || {
    echo "Warning: Snort not available in repos. Attempting manual install …"
    apt-get install -y libdaq-dev libdnet-dev libluajit-5.1-dev libpcre3-dev zlib1g-dev
    echo "Please install Snort manually from https://www.snort.org/downloads"
}

# Python virtual environment
echo "[5/7] Setting up Python virtual environment …"
INSTALL_DIR="/opt/iot-ids-system"
if [[ ! -d "$INSTALL_DIR" ]]; then
    echo "Error: Project not found at $INSTALL_DIR"
    echo "Clone the project first: git clone <repo> $INSTALL_DIR"
    # Continue anyway for dependency installation
fi

if [[ -d "$INSTALL_DIR" ]]; then
    cd "$INSTALL_DIR"
    python3 -m venv venv
    source venv/bin/activate
    pip install --upgrade pip setuptools wheel
    pip install -r requirements.txt
fi

# Attack simulation tools (for testing)
echo "[6/7] Installing attack simulation tools …"
apt-get install -y hping3 hydra || {
    echo "Warning: Some attack tools not available. Install manually if needed."
}

# System monitoring
echo "[7/7] Installing monitoring tools …"
apt-get install -y htop iotop sysstat

# Create systemd service
echo "Creating systemd service …"
cat > /etc/systemd/system/iot-ids.service << 'EOF'
[Unit]
Description=IoT Intrusion Detection System
After=network.target
Wants=network-online.target

[Service]
Type=simple
User=root
WorkingDirectory=/opt/iot-ids-system
Environment=IDS_INTERFACE=eth0
ExecStart=/opt/iot-ids-system/venv/bin/python main.py --interface eth0 --api
Restart=always
RestartSec=10
StandardOutput=journal
StandardError=journal
# Resource limits for Raspberry Pi
MemoryMax=512M
CPUQuota=80%

[Install]
WantedBy=multi-user.target
EOF

systemctl daemon-reload
echo "Service created. Enable with: sudo systemctl enable iot-ids"

echo ""
echo "========================================"
echo "  Installation Complete!"
echo "========================================"
echo ""
echo "Next steps:"
echo "  1. Clone project to /opt/iot-ids-system"
echo "  2. Place CICIDS2017 dataset in data/cicids2017/"
echo "  3. Train the model: python -m ml_pipeline.train_model"
echo "  4. Start the IDS:   sudo python main.py --interface eth0 --api"
echo "  5. Or use systemd:  sudo systemctl start iot-ids"
echo ""
