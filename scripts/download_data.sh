#!/usr/bin/env bash
# Fetch APTOS 2019 (Kaggle API) and IDRiD (Hugging Face) for TrustLens DR.
#
# Before the first run:
#   1. kaggle.com -> Settings -> API -> Create New Token, then save it:
#        mkdir -p ~/.kaggle && echo <TOKEN> > ~/.kaggle/access_token && chmod 600 ~/.kaggle/access_token
#   2. Open https://www.kaggle.com/competitions/aptos2019-blindness-detection
#      and accept the competition rules (once per Kaggle account).
#
# Usage:  bash scripts/download_data.sh [aptos|idrid|all]
set -euo pipefail

cd "$(dirname "$0")/.."                       # run from the repo root
DATASET="${1:-all}"

if [ -d venv ]; then source venv/bin/activate; fi
python -m src.download --dataset "$DATASET"
