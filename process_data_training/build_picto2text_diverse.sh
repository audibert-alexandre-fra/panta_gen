#!/bin/bash
# Diverse picto2text training set: 8k samples per source corpus (cosmo, gute, propicto_commonvoice, viki, wikihow) = 40k,
# without simple lemmas, then pre-tokenized. No GPU needed (no audio).
# Usage: bash build_picto2text_diverse.sh [latent|id]   -> pretokenized_picto2text_diverse_<mode>/
set -e
cd "$(dirname "$0")"
MODE=${1:-latent}
uv run python sample_picto2text_diverse.py --per-corpus 8000 --seed 42
OUTPUT_DIR=$PWD/pretokenized_picto2text_diverse_$MODE MAX_WORKERS=5 \
    uv run python build_dataset.py --config config_data_diverse.yaml --picto-input-mode $MODE
