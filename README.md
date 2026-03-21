# 🛡️ IoT Intrusion Detection System

A production-grade, **decision-based Hybrid Intrusion Detection System (IDS)** combining signature-based detection (Snort) and ML-based anomaly detection for IoT network monitoring on resource-constrained devices.

This system is not a pure classifier. It is designed as an uncertainty-aware decision system: model probabilities are calibrated, thresholded per class, and routed to `UNKNOWN` when confidence is insufficient.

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
│  │  Signature   │ │   ML Engine  │  │
│  │  Detection   │ │  (2-Stage)   │  │
│  │   (Snort)    │ │ + Decision   │  │
│  └──────┬───────┘ │   Policy     │  │
│         │         └──────┬───────┘  │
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

- **Dual detection**: Signature (Snort) + ML anomaly detection for known and previously unseen patterns
- **Decision-aware ML**: Probability-based inference with per-class thresholds and `UNKNOWN` routing
- **Two-stage IDS mode**: Stage 1 attack gate (attack/benign), Stage 2 attack-type classification
- **Leakage-safe training**: Train/test isolation, train-only feature selection, train-only resampling
- **Imbalance handling**: Rare-class policy, SMOTE/ADASYN/SMOTEENN, class-weight control
- **Operational evaluation**: Macro F1, balanced accuracy, per-class precision/recall, FPR/FNR
- **Security hardening**: Strict auth, no unsafe fallback secrets, request-size validation, secure model loading
- **Rate limiting**: HTTP middleware and WebSocket connection controls, with optional Redis backend
- **Monitoring signals**: Unknown rate, confidence quantiles, KL/PSI drift heuristics, feedback metrics
- **REST API**: FastAPI with secure WebSocket support for live dashboards
- **Web dashboard**: Next.js + TypeScript + Tailwind CSS + Recharts
- **Structured logging**: JSON logs + SQLite database persistence
- **Deployment-ready**: Docker/Compose + CI pipeline + artifact checksum validation
- **Raspberry Pi ready**: Lightweight runtime with deployment guide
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
│   │   ├── two_stage_detector.py    # Stage 1/Stage 2 runtime orchestration
│   │   └── snort_detector.py        # Snort signature detection manager
│   ├── security/
│   │   ├── auth.py                  # Token issue/verification
│   │   ├── rate_limit.py            # HTTP/WS rate limiting
│   │   └── token_cli.py             # Token generation CLI
│   ├── monitoring/
│   │   └── drift_monitor.py         # Drift and decision-quality signals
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
│   ├── capture_traffic.sh           # Standalone capture utility
│   └── verify_artifacts.py          # SHA256 artifact verification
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
│   ├── test_ids.py                  # Unit & integration tests
│   └── test_security_policy.py      # Security and decision-policy tests
│
├── data/                            # Dataset directory
├── logs/                            # Log files
└── README.md
```

---

## Quick Start

Prerequisites:
- Python 3.11+
- pip
- tshark/tcpdump for live capture mode
- Snort for signature mode outside simulation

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

# Optional developer tooling (tests, lint, type checks)
pip install -r requirements-dev.txt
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

# Imbalance-aware training (recommended for CICIDS2017)
python -m ml_pipeline.train_model --model rf --resampler smote --rare-strategy merge --min-class-count 20 --class-weight auto

# Decision-aware IDS training (recommended)
python -m ml_pipeline.train_model --model rf --resampler smote --rare-strategy merge --min-class-count 20 --class-weight auto --calibration-size 0.15 --unknown-label UNKNOWN

# Two-stage training (stage1 binary gate + stage2 multiclass classifier)
python -m ml_pipeline.train_two_stage --data-dir data/cicids2017 --output ml_pipeline/models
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

# API token protection (recommended in production)
IDS_API_TOKEN=change-me python main.py --simulate --api

# Expiring bearer token (preferred for production)
set IDS_API_SECRET=change-me-secret
python -m backend.security.token_cli --subject analyst1 --role admin --ttl 3600
# Use returned token in Authorization header: Bearer <token>

# Force startup failure if ML artifacts are missing or invalid
python main.py --simulate --api --require-ml-detector

# Distributed rate limiting (multi-instance)
set IDS_REDIS_URL=redis://localhost:6379/0
python main.py --simulate --api
```

### 4. Start the Dashboard (optional)

```bash
cd frontend/ids-dashboard
npm install
npm run dev
# Open http://localhost:3000

# If API auth is enabled, pass token to dashboard runtime
# Linux/macOS: export NEXT_PUBLIC_API_TOKEN=<token>
# Windows PowerShell: $env:NEXT_PUBLIC_API_TOKEN="<token>"
```

### 5. Docker Deployment

```bash
# Start backend + redis (distributed rate limit enabled)
docker compose up --build

# Train two-stage models in container
docker compose --profile ml run --rm ml-trainer
```

Key environment variables:
- `IDS_API_SECRET`
- `IDS_API_TOKEN`
- `IDS_STRICT_CONFIG`
- `IDS_REDIS_URL`
- `IDS_REDIS_PREFIX`
- `IDS_INTERFACE`
- `IDS_POSTGRES_PASSWORD`
- `IDS_CORS_ORIGINS`
- `IDS_SSL_CERTFILE`
- `IDS_SSL_KEYFILE`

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
| GET | `/api/monitoring/metrics` | Drift and decision quality metrics |
| POST | `/api/monitoring/feedback` | Ground-truth feedback for FPR/FNR and per-class metrics |
| POST | `/api/auth/revoke` | Revoke an issued bearer token |
| WS | `/ws/alerts` | Real-time alert stream |

Auth:
- Preferred: `Authorization: Bearer <token>` with `IDS_API_SECRET`
- Backward-compatible: `x-api-token` with `IDS_API_TOKEN`
- Browser WebSocket auth: `Sec-WebSocket-Protocol: token.<token>` (query-token auth is intentionally not supported)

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
3. **Label Policy** – Normalize classes and apply rare-class strategy (keep/merge/drop)
4. **Encode Labels** – LabelEncoder for attack categories
5. **Train/Test Split** – Stratified split before feature selection (leakage-safe)
6. **Feature Selection** – Fitted on train split only and applied to test split
7. **Feature Scaling** – StandardScaler persisted for runtime parity
8. **Model Training** – Random Forest/KNN with optional macro-focused tuning
9. **Decision Calibration** – Per-class confidence thresholds with `UNKNOWN` routing
10. **Evaluation** – Macro/weighted metrics, balanced accuracy, confusion matrix, attack-level FPR/FNR
11. **Artifact Export** – Model, scaler, encoder, decision policy, and SHA256 sidecars

Important: this system is optimized for reliable operational decisions, not benchmark-only accuracy.

Runtime modes:
- Single-stage IDS: default (`rf_model.pkl` + decision policy)
- Two-stage IDS: enable in config and provide stage-1 artifacts

Train both stages automatically:

```bash
python -m ml_pipeline.train_two_stage --data-dir data/cicids2017 --output ml_pipeline/models
```

---

## Decision System (Critical)

At inference time, the system performs decision logic instead of forced class assignment:

1. Compute class probabilities using `predict_proba`.
2. Score classes against risk-adjusted, class-specific thresholds.
3. Select only classes that pass threshold constraints; otherwise apply global fallback threshold.
4. Route unresolved low-confidence outcomes to `UNKNOWN`.
5. Trigger attack alerts only for confirmed decisions (not uncertain outputs).

Why this is required:
- CICIDS-like datasets are noisy, imbalanced, and partially inconsistent.
- Class boundaries overlap in real traffic.
- Perfect classification is impossible in practice.
- For IDS operations, controlled false positives and transparent uncertainty are more useful than forced labels.

---

## Security Hardening

Implemented hardening controls include:

- Removed unsafe fallback authentication defaults.
- Strict token verification for API access.
- Secure WebSocket auth path for browser clients via subprotocol.
- No query-string token authentication.
- HTTP request-size enforcement and malformed header handling.
- HTTP and WebSocket rate limiting.
- Improved limiter identity derivation via token hashing and proxy-aware client extraction.
- Secure model/scaler/encoder/policy loading with integrity checks.
- Stronger ML load failure visibility in runtime logs.

Production guidance:
- Always configure `IDS_API_SECRET`.
- Prefer short-lived bearer tokens over static long-lived tokens.
- Keep auth enabled outside isolated local development.

---

## Evaluation and Reliability Metrics

Primary metrics used for model quality and operational risk:

- Macro F1
- Balanced Accuracy
- Per-class Precision/Recall
- Attack-level FPR/FNR
- Unknown Rate
- Confidence distribution diagnostics

Accuracy alone is insufficient for this IDS due to class imbalance and label noise.

Why accuracy is misleading here:
- With imbalanced traffic, high accuracy can hide poor attack recall.
- A model that over-predicts BENIGN may look good on accuracy but fail operationally.
- Macro F1 and attack-level FNR/FPR directly represent IDS risk tradeoffs.

---

## Monitoring and Observability

Runtime monitoring includes:

- Unknown-rate tracking
- Confidence summary (`mean`, `p10`, `p90`)
- Confidence drift heuristics (KL divergence and PSI)
- Feedback-based FPR/FNR and per-class precision/recall
- Drift alerts exposed through API and dashboard

These signals support retraining and threshold recalibration decisions in production.

Artifacts saved to `ml_pipeline/models/`:
- `rf_model.pkl` or `knn_model.pkl`
- `scaler.pkl`
- `label_encoder.pkl`
- `feature_names.txt`
- `decision_policy.json`
- `rf_model.pkl.sha256` (model integrity checksum)
- `scaler.pkl.sha256`
- `label_encoder.pkl.sha256`
- `decision_policy.json.sha256`
- `metrics.json`
- `classification_report.txt`
- `confusion_matrix.png`

Two-stage additional artifacts:
- `stage1_model.pkl`
- `stage1_scaler.pkl`
- `stage1_label_encoder.pkl`
- `stage1_decision_policy.json`
- `stage1_*.sha256`
- `two_stage_training_summary.json`

CI pipeline:
- `.github/workflows/ci.yml` runs install, compile checks, tests, artifact verification, and Docker builds.

---

## Expected Behavior and Limitations

- The system is expected to reduce high-confidence false positives versus forced argmax classification.
- `UNKNOWN` decisions are expected behavior under uncertainty.
- Performance varies by environment, capture quality, and traffic mix.
- No IDS can guarantee perfect detection on noisy, evolving traffic.
- Signature detection covers known patterns; ML improves unknown-pattern handling but still requires monitoring and periodic retraining.

Operational limitations:
- Thresholds are data-dependent and may require recalibration per deployment environment.
- Rare attack classes may remain unstable without sufficient labeled samples.
- Drift alerts are heuristics and should trigger investigation, not automatic blocking by default.

---

## Repository Hygiene

This repository is configured for GitHub-ready collaboration:

- Runtime dependencies live in `requirements.txt`.
- Development-only tooling lives in `requirements-dev.txt`.
- Generated artifacts, local secrets, model files, logs, and virtual environments are excluded via `.gitignore`.
- Model artifacts are accompanied by checksums for integrity verification in production workflows.

---

## Final Validation Checklist

Run this before opening a release PR:

```bash
# 1) Install runtime + dev dependencies
pip install -r requirements.txt
pip install -r requirements-dev.txt

# 2) Static validation
python -m py_compile main.py
python -m py_compile ml_pipeline/train_model.py
python -m py_compile backend/api/routes.py

# 3) Tests
pytest tests -q

# 4) Optional container smoke check
docker compose config

# 5) API health check
curl http://localhost:8000/api/health
```

---

## Future Improvements

- Persist drift and feedback state for cross-instance long-horizon analysis.
- Expand integration tests for two-stage routing and failure-mode coverage.
- Add automated threshold recalibration workflows from validated feedback.
- Strengthen secret management integration (vault/KMS).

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
| Backend       | Python 3.10+                              |
| ML            | scikit-learn, NumPy, Pandas               |
| Capture       | PyShark, tcpdump                          |
| Signatures    | Snort 2.9+/3.x                            |
| API           | FastAPI + Uvicorn                         |
| Database      | SQLAlchemy + SQLite                       |
| Security      | HMAC token auth + rate limiting + checksum validation |
| Frontend      | Next.js 14 + TypeScript + Tailwind CSS    |
| Charts        | Recharts                                  |
| Deployment    | Docker, Docker Compose, systemd, Raspberry Pi OS |
| CI/CD         | GitHub Actions                            |

---

## License

MIT License
