#!/bin/bash
#SBATCH --job-name=panta_instruct_json
#SBATCH --partition=archive         # partition qui peut accéder au STORE
#SBATCH --account=oou@cpu           # compte valide pour archive/cpu
#SBATCH --ntasks=1
#SBATCH --time=04:00:00
#SBATCH --output=%x_%j.out

# 1) HF -> audio/*.wav + panta_instruct.json (french_instruct removed -> panta_instruct_test_french_instruct.json)
# 2) Remove invalid samples -> panta_instruct_processed.json
uv run python -u prepare_hf_dataset.py
uv run python -u process_json.py panta_instruct
