#!/usr/bin/env bash
# ============================================================
# capture_traffic.sh – Standalone traffic capture utility
# ============================================================
set -euo pipefail

INTERFACE="${1:-eth0}"
OUTPUT_DIR="$(dirname "$(dirname "${BASH_SOURCE[0]}")")/data/pcaps"
mkdir -p "$OUTPUT_DIR"

TIMESTAMP=$(date +%Y%m%d_%H%M%S)
OUTPUT_FILE="$OUTPUT_DIR/capture_${TIMESTAMP}.pcap"

echo "Capturing traffic on $INTERFACE → $OUTPUT_FILE"
echo "Press Ctrl+C to stop."

if [[ "$(uname)" == "Linux" ]] && [[ $EUID -ne 0 ]]; then
    sudo tcpdump -i "$INTERFACE" -w "$OUTPUT_FILE" -n
else
    tcpdump -i "$INTERFACE" -w "$OUTPUT_FILE" -n
fi

echo "Capture saved to $OUTPUT_FILE"
