#!/usr/bin/env bash
# Install HPSv2 from source (not available on PyPI).
# Run once after: pip install -r requirements.txt

set -e

echo "Installing HPSv2 from GitHub..."
pip install git+https://github.com/tgxs002/HPSv2.git

echo ""
echo "HPSv2 installed successfully."
echo "Model weights will be downloaded automatically on first use."
echo ""
echo "If the weight download fails with an authentication error, run:"
echo "  huggingface-cli login"
