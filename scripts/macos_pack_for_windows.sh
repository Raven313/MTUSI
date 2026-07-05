#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p transfer
STAMP=$(date +%Y%m%d_%H%M%S)
ZIP="transfer/document_extraction_trained_${STAMP}.zip"
zip -r "$ZIP" exports runs/comparison reports configs src README_RU.md MACOS_TRAINING.md WINDOWS_INFERENCE.md -x "*.DS_Store"
echo "[pack] wrote $ZIP"
