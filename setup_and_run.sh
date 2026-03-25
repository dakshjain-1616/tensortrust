#!/usr/bin/env bash
# TensorTrust — Setup and Demo Runner
# Run this script to install dependencies and generate demo outputs.
set -e

echo "🛡️  TensorTrust Setup & Demo Runner"
echo "======================================"

# 1. Fix huggingface_hub version compatibility
echo "→ Pinning huggingface_hub to 0.20.3..."
pip install huggingface_hub==0.20.3 --force-reinstall -q

# 2. Install remaining dependencies
echo "→ Installing dependencies..."
pip install -r requirements.txt -q

# 3. Run demo to generate outputs
echo "→ Running demo..."
python3 demo.py

echo ""
echo "✓ Done. Outputs are in ./outputs/"
echo "  Open outputs/summary_report.html for the full visual report."
