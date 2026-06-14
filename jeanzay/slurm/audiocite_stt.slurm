#!/bin/bash
#SBATCH --job-name=jodas_1
#SBATCH --partition=archive         # partition qui peut accéder au STORE
#SBATCH --account=oou@cpu           # compte valide pour archive/cpu
#SBATCH --ntasks=1
#SBATCH --time=15:00:00
#SBATCH --output=%x_%j.out

uv run python -u build_dataset.py config_data_audiocite.yaml