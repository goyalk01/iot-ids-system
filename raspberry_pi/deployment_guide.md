# Raspberry Pi Deployment Guide

## Overview

This folder provides a lightweight deployment path for running the IDS on Raspberry Pi OS.

The deployment module is designed for:
- quick setup from a fresh Pi,
- low operational overhead,
- stable long-running service execution.

---

## Requirements

Minimum:
- Raspberry Pi 4
- 2 GB RAM
- Raspberry Pi OS (Bookworm, 64-bit preferred)
- 16 GB microSD

Recommended:
- Raspberry Pi 4 (4 GB+)
- Wired network capture interface
- 32 GB microSD

---

## 1) Clone and Install

	git clone <your-repo-url> /opt/iot-ids-system
	cd /opt/iot-ids-system
	bash raspberry_pi/install_dependencies.sh

Installer behavior:
- updates apt index,
- installs required system packages,
- creates .venv,
- installs Python runtime dependencies from requirements.txt,
- configures packet-capture permissions.

Optional modes:
	# Full mode (adds optional test tools)
	bash raspberry_pi/install_dependencies.sh --full

	# Skip Snort installation
	bash raspberry_pi/install_dependencies.sh --no-snort

---

## 2) Provide Model Artifacts

If model artifacts already exist, place them in:

ml_pipeline/models/

Required runtime artifacts:
- rf_model.pkl (or stage model files)
- scaler.pkl
- label_encoder.pkl
- decision_policy.json
- checksum sidecars (*.sha256)

For low-resource Pi setups, train on a stronger machine and copy artifacts to the Pi.

---

## 3) Run IDS Manually

	# Simulated mode (safe smoke test)
	bash raspberry_pi/run_ids.sh --simulate

	# Live capture mode
	bash raspberry_pi/run_ids.sh --live --interface eth0

Common options:
- --no-api disables FastAPI server
- --allow-missing-ml allows startup without loaded ML artifacts
- --rate and --count tune simulation workload

---

## 4) Auto-Start with systemd (Optional)

Copy the provided service template:

	sudo cp raspberry_pi/ids.service /etc/systemd/system/iot-ids.service
	sudo systemctl daemon-reload
	sudo systemctl enable iot-ids
	sudo systemctl start iot-ids

Inspect status/logs:

	sudo systemctl status iot-ids
	sudo journalctl -u iot-ids -f

If your project path or user differs, update these fields in /etc/systemd/system/iot-ids.service:
- User=
- WorkingDirectory=
- ExecStart=

---

## 5) Expected Behavior

When running correctly:
- service starts without repeated crashes,
- traffic capture runs (live mode) or simulated packets are generated,
- feature extraction and detection pipeline execute continuously,
- alerts are generated and available via API endpoints,
- process auto-restarts on failure under systemd.

---

## 6) Reliability Notes for Edge Devices

- Prefer Random Forest artifacts trained offline.
- Keep log level at INFO in production.
- Avoid running frontend/build tooling on the Pi.
- Use simulated mode first to validate installation.

---

## 7) Limitations

- Raspberry Pi is not suitable for very high-throughput mirrored networks.
- Training large models directly on Pi is slow and memory-constrained.
- Detection quality depends on provided model artifacts and feature compatibility.

---

## 8) Troubleshooting

| Issue | Action |
|---|---|
| Permission error for capture | Re-login after installer (group update) or run with proper capture permissions |
| tshark/tcpdump missing | Re-run installer and verify apt connectivity |
| ML detector not ready | Check files in ml_pipeline/models/ and checksum sidecars |
| API not reachable | Confirm --api mode and port 8000 availability |
| Service restart loop | journalctl -u iot-ids -n 200 and verify WorkingDirectory / ExecStart |

