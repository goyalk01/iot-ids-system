# 🛡️ IoT Intrusion Detection System

A production-quality **Hybrid Intrusion Detection System (IDS)** combining signature-based detection (Snort) and anomaly-based detection (Machine Learning) for IoT network monitoring on resource-constrained devices.

Based on the IEEE research paper: *"Implementing a Lightweight Intrusion Detection System on Resource-Constrained Devices."*

---

## Architecture

```
Network Traffic
     │
     ▼
┌─────────────────┐
│ Traffic Capture  │  ← PyShark / tcpdump
│ (Packet Capture) │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│    Feature       │  ← CICIDS2017-compatible flow features
│   Extraction     │
└────────┬────────┘
         │
         ▼
┌─────────────────────────────────────┐
│         Detection Engine            │
│  ┌──────────────┐ ┌──────────────┐  │
│  │  Signature   │ │   Anomaly    │  │
│  │  Detection   │ │  Detection   │  │
│  │   (Snort)    │ │    (ML)      │  │
│  └──────┬───────┘ └──────┬───────┘  │
└─────────┼────────────────┼──────────┘
          │                │
          ▼                ▼
┌─────────────────────────────────────┐
│        Alert Processing             │
│  (Dedup → Severity → Persistence)   │
└────────────────┬────────────────────┘
                 │
     ┌───────────┼───────────┐
     ▼           ▼           ▼
 CLI Output  Dashboard    Email
             (Next.js)   (Optional)
```

---

## Features

- **Dual detection**: Signature (Snort) + Anomaly (ML) for both known and unknown threats
- **Real-time monitoring**: Live packet capture and classification
- **ML models**: Random Forest & KNN trained on CICIDS2017 dataset
- **REST API**: FastAPI with WebSocket support for live dashboards
- **Web dashboard**: Next.js + TypeScript + Tailwind CSS + Recharts
- **Structured logging**: JSON logs + SQLite database persistence
- **Raspberry Pi ready**: Lightweight, with systemd service and deployment guide
- **Simulated mode**: Full development workflow without root or live network

---

## Project Structure

```
iot-ids-system/
├── main.py                          # CLI entry point & IDS orchestrator
├── requirements.txt                 # Python dependencies
├── pyproject.toml                   # Project metadata & build config
│
├── backend/
│   ├── config/
│   │   └── settings.py              # Central configuration
│   ├── traffic_capture/
│   │   └── capture.py               # PyShark, tcpdump & simulated capture
│   ├── feature_engineering/
│   │   └── extractor.py             # Flow-level feature extraction
│   ├── detection/
│   │   ├── ml_detector.py           # ML anomaly detection engine
│   │   └── snort_detector.py        # Snort signature detection manager
│   ├── alerting/
│   │   └── processor.py             # Alert merging, dedup, persistence
│   ├── notification/
│   │   └── notifier.py              # CLI, dashboard, email notifications
│   ├── logging_system/
│   │   └── logger.py                # JSON structured logging
│   ├── database/
│   │   └── models.py                # SQLAlchemy ORM models
│   └── api/
│       └── routes.py                # FastAPI REST + WebSocket endpoints
│
├── ml_pipeline/
│   ├── data_preprocessing.py        # Dataset loading & cleaning
│   ├── feature_selection.py         # Variance, correlation & importance
│   ├── train_model.py               # End-to-end training pipeline
│   ├── evaluate_model.py            # Metrics, confusion matrix, reports
│   └── models/                      # Serialised model artifacts
│
├── frontend/
│   └── ids-dashboard/               # Next.js + TypeScript dashboard
│       └── src/
│           ├── app/page.tsx          # Main dashboard page
│           ├── components/           # React components
│           └── types/                # TypeScript interfaces
│
├── scripts/
│   ├── start_ids.sh                 # Launch script
│   └── capture_traffic.sh           # Standalone capture utility
│
├── snort/
│   ├── snort.conf                   # Snort configuration
│   └── rules/local.rules            # Custom IDS detection rules
│
├── raspberry_pi/
│   ├── deployment_guide.md          # Full deployment guide
│   └── install_dependencies.sh      # Automated Pi setup script
│
├── tests/
│   └── test_ids.py                  # Unit & integration tests
│
├── data/                            # Dataset directory
├── logs/                            # Log files
└── README.md
```

---

## Quick Start

### 1. Installation

```bash
# Clone the project
git clone <repo-url> iot-ids-system
cd iot-ids-system

# Create virtual environment
python -m venv venv
source venv/bin/activate  # Linux/macOS
venv\Scripts\activate     # Windows

# Install dependencies
pip install -r requirements.txt
```

### 2. Train the ML Model

```bash
# Download CICIDS2017 dataset and place CSVs in data/cicids2017/
# https://www.unb.ca/cic/datasets/ids-2017.html

# Train Random Forest (with 10% sample for quick test)
python -m ml_pipeline.train_model --data-dir data/cicids2017 --model rf --sample 0.1

# Train KNN
python -m ml_pipeline.train_model --data-dir data/cicids2017 --model knn --sample 0.1

# Full training with hyper-parameter tuning
python -m ml_pipeline.train_model --model rf --tune
```

### 3. Run the IDS

```bash
# Simulated mode (no root needed – for development)
python main.py --simulate --attack syn_flood

# Simulated mode with API server
python main.py --simulate --api

# Live capture (requires root/admin)
sudo python main.py --interface eth0 --api

# Debug mode
python main.py --simulate --debug --api
```

### 4. Start the Dashboard (optional)

```bash
cd frontend/ids-dashboard
npm install
npm run dev
# Open http://localhost:3000
```

---

## CLI Options

```
python main.py [OPTIONS]

Options:
  -i, --interface IFACE     Network interface (default: eth0)
  --simulate                Use simulated traffic
  --attack TYPE             Attack type: normal|syn_flood|ping_flood|ssh_brute
  --rate FLOAT              Packets per second for simulation (default: 10)
  --count INT               Total packets (0 = infinite)
  --model PATH              Path to ML model (.pkl)
  --scaler PATH             Path to scaler (.pkl)
  --api                     Start FastAPI server
  --port INT                API port (default: 8000)
  --debug                   Enable debug logging
```

---

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/api/health` | System health check |
| GET | `/api/alerts` | Recent alerts (paginated) |
| GET | `/api/alerts/stats` | Alert statistics |
| GET | `/api/traffic/summary` | Network traffic summary |
| GET | `/api/model/info` | ML model metadata |
| GET | `/api/system/stats` | CPU/memory/uptime |
| GET | `/api/system/logs` | System log entries |
| WS | `/ws/alerts` | Real-time alert stream |

---

## Testing Attacks

```bash
# SYN Flood (from attacker machine)
sudo hping3 -S --flood -p 80 <target-ip>

# Ping Flood
sudo hping3 --icmp --flood <target-ip>

# SSH Brute Force
hydra -l admin -P wordlist.txt ssh://<target-ip>

# Port Scan
nmap -sS -p 1-1000 <target-ip>
```

---

## ML Training Pipeline

The ML pipeline follows these steps:

1. **Load Dataset** – CICIDS2017 CSV files
2. **Clean Data** – Remove duplicates, handle NaN/Inf, drop constant columns
3. **Encode Labels** – LabelEncoder for attack categories
4. **Feature Selection** – Variance filter → Correlation filter → Tree importance
5. **Train/Test Split** – Stratified 80/20
6. **Feature Scaling** – StandardScaler
7. **Model Training** – Random Forest or KNN with optional GridSearchCV
8. **Evaluation** – Accuracy, Precision, Recall, F1, Confusion Matrix

Artifacts saved to `ml_pipeline/models/`:
- `rf_model.pkl` or `knn_model.pkl`
- `scaler.pkl`
- `label_encoder.pkl`
- `feature_names.txt`
- `metrics.json`
- `classification_report.txt`
- `confusion_matrix.png`

---

## Raspberry Pi Deployment

See [raspberry_pi/deployment_guide.md](raspberry_pi/deployment_guide.md) for full instructions.

```bash
# Quick start on Pi
sudo bash raspberry_pi/install_dependencies.sh
python -m ml_pipeline.train_model --model rf --sample 0.1 --top-k 15
sudo python main.py --interface eth0 --api
```

---

## Tech Stack

| Component     | Technology                                |
|---------------|-------------------------------------------|
| Backend       | Python 3.11+                              |
| ML            | scikit-learn, NumPy, Pandas               |
| Capture       | PyShark, tcpdump                          |
| Signatures    | Snort 2.9+/3.x                            |
| API           | FastAPI + Uvicorn                         |
| Database      | SQLAlchemy + SQLite                       |
| Frontend      | Next.js 14 + TypeScript + Tailwind CSS    |
| Charts        | Recharts                                  |
| Deployment    | systemd, Raspberry Pi OS                  |

---

## License

MIT License
