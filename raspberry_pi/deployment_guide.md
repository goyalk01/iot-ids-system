# Raspberry Pi Deployment Guide

## Overview

This guide covers deploying the IoT Intrusion Detection System on a **Raspberry Pi 4** for real-time IoT network monitoring.

---

## Hardware Requirements

| Component | Minimum | Recommended |
|-----------|---------|-------------|
| Model | Raspberry Pi 4 (2 GB) | Raspberry Pi 4 (4 GB+) |
| Storage | 16 GB microSD | 32 GB+ microSD (Class 10) |
| Network | Ethernet port | Ethernet + Wi-Fi |
| Power | USB-C 5V 3A | Official RPi PSU |

---

## Software Prerequisites

- Raspberry Pi OS (64-bit, Bookworm) or Ubuntu Server 22.04+
- Python 3.11+
- Snort 2.9+ or 3.x
- tshark / tcpdump

---

## Step 1: Flash the OS

1. Download Raspberry Pi Imager from https://www.raspberrypi.com/software/
2. Flash **Raspberry Pi OS (64-bit)** to your microSD card
3. Enable SSH:
   ```bash
   touch /boot/ssh
   ```
4. Configure Wi-Fi (optional):
   ```bash
   cat > /boot/wpa_supplicant.conf << EOF
   country=US
   ctrl_interface=DIR=/var/run/wpa_supplicant GROUP=netdev
   update_config=1
   network={
       ssid="YOUR_NETWORK"
       psk="YOUR_PASSWORD"
   }
   EOF
   ```

---

## Step 2: Initial Setup

```bash
# SSH into your Pi
ssh pi@<raspberry-pi-ip>

# Update system
sudo apt update && sudo apt upgrade -y

# Set timezone
sudo timedatectl set-timezone UTC
```

---

## Step 3: Install the IDS

```bash
# Clone the project
sudo git clone <your-repo-url> /opt/iot-ids-system
cd /opt/iot-ids-system

# Run the automated installer
sudo bash raspberry_pi/install_dependencies.sh
```

This script installs:
- Python 3 + virtual environment
- tcpdump, tshark, Snort
- All Python dependencies
- systemd service file
- Attack simulation tools (hping3, hydra)

---

## Step 4: Train the ML Model

### Option A: Train on the Pi (slow but self-contained)

```bash
cd /opt/iot-ids-system
source venv/bin/activate

# Place CICIDS2017 CSV files in data/cicids2017/
# Download from: https://www.unb.ca/cic/datasets/ids-2017.html

# Train with a sample for speed
python -m ml_pipeline.train_model \
    --data-dir data/cicids2017 \
    --model random_forest \
    --sample 0.1 \
    --top-k 20
```

### Option B: Train on a laptop, deploy to Pi (recommended)

1. Train on your development machine:
   ```bash
   python -m ml_pipeline.train_model --data-dir data/cicids2017 --model rf
   ```
2. Copy the trained model to the Pi:
   ```bash
   scp ml_pipeline/models/*.pkl pi@<raspberry-pi-ip>:/opt/iot-ids-system/ml_pipeline/models/
   ```

---

## Step 5: Configure the IDS

Edit settings via environment variables or modify `backend/config/settings.py`:

```bash
# Key environment variables
export IDS_INTERFACE=eth0       # Network interface to monitor
export IDS_DEBUG=1              # Enable debug logging (optional)
```

### Network Interface Selection

- **eth0** – Monitor wired Ethernet traffic
- **wlan0** – Monitor Wi-Fi traffic
- **br0** – If using a bridge for inline monitoring

---

## Step 6: Run the IDS

### Manual Start

```bash
cd /opt/iot-ids-system
source venv/bin/activate

# Basic monitoring
sudo python main.py --interface eth0

# With API dashboard
sudo python main.py --interface eth0 --api

# Debug mode
sudo python main.py --interface eth0 --api --debug
```

### Systemd Service (Production)

```bash
# Enable and start
sudo systemctl enable iot-ids
sudo systemctl start iot-ids

# Check status
sudo systemctl status iot-ids

# View logs
sudo journalctl -u iot-ids -f
```

---

## Step 7: Access the Dashboard

If started with `--api`:

- API: `http://<raspberry-pi-ip>:8000/api/health`
- Alerts: `http://<raspberry-pi-ip>:8000/api/alerts`
- WebSocket: `ws://<raspberry-pi-ip>:8000/ws/alerts`

If the Next.js dashboard is deployed:

- Dashboard: `http://<raspberry-pi-ip>:3000`

---

## Step 8: Test the System

### From another machine on the network:

```bash
# SYN Flood test
sudo hping3 -S --flood -p 80 <raspberry-pi-ip>

# Ping flood
sudo hping3 --icmp --flood <raspberry-pi-ip>

# SSH brute force (use Hydra)
hydra -l admin -P /usr/share/wordlists/rockyou.txt ssh://<raspberry-pi-ip>

# Port scan
nmap -sS -p 1-1000 <raspberry-pi-ip>
```

You should see alerts appear in:
- Terminal output
- API endpoint `/api/alerts`
- WebSocket stream
- Log file `logs/ids.log`

---

## Performance Tuning

### CPU Optimization

```bash
# Monitor CPU usage
htop

# The IDS service is capped at 80% CPU via systemd
# Adjust in /etc/systemd/system/iot-ids.service:
# CPUQuota=80%
```

### Memory Optimization

```bash
# Monitor memory
free -h

# Limit is 512M via systemd
# Adjust in service file: MemoryMax=512M
```

### Feature Reduction

For better performance on the Pi, train with fewer features:

```bash
python -m ml_pipeline.train_model --top-k 15  # Use only top 15 features
```

### Use KNN for Lower Memory

KNN can use less memory than Random Forest for small models:

```bash
python -m ml_pipeline.train_model --model knn --top-k 15
```

---

## Network Topology

### Recommended Setup

```
[IoT Devices] ──→ [Switch/Router] ──→ [Internet]
                        │
                   [Port Mirror]
                        │
                  [Raspberry Pi]
                    (IDS Monitor)
```

Configure your switch/router to **mirror all traffic** to the Pi's Ethernet port.

### Inline Mode (Advanced)

```
[IoT Devices] ──→ [Raspberry Pi] ──→ [Router] ──→ [Internet]
                   (Bridge Mode)
```

```bash
# Set up bridge
sudo apt install bridge-utils
sudo brctl addbr br0
sudo brctl addif br0 eth0 eth1
sudo ifconfig br0 up

# Monitor the bridge
sudo python main.py --interface br0 --api
```

---

## Troubleshooting

| Issue | Solution |
|-------|----------|
| Permission denied | Run with `sudo` for raw packet capture |
| Snort not found | Install: `sudo apt install snort` |
| tshark not found | Install: `sudo apt install tshark` |
| High CPU usage | Reduce `--rate`, use fewer features (`--top-k 15`) |
| No alerts showing | Check interface name (`ip link show`) |
| Database locked | Stop other IDS instances first |
| Model not loading | Verify model files in `ml_pipeline/models/` |

---

## Maintenance

### Log Rotation

Logs auto-rotate at 10 MB (configurable in settings). To clean old logs:

```bash
find /opt/iot-ids-system/logs -name "*.log.*" -mtime +30 -delete
```

### Database Cleanup

```bash
# SQLite vacuum
sqlite3 /opt/iot-ids-system/data/ids.db "DELETE FROM alerts WHERE timestamp < datetime('now', '-30 days'); VACUUM;"
```

### Model Retraining

Retrain periodically with fresh data to maintain detection accuracy:

```bash
# Monthly cron job (add to crontab)
0 2 1 * * cd /opt/iot-ids-system && venv/bin/python -m ml_pipeline.train_model --data-dir data/cicids2017 --model rf
```
