#!/bin/bash
#SBATCH --job-name=audiocite_parquet_tts
#SBATCH --partition=archive
#SBATCH --account=oou@cpu
#SBATCH --ntasks=1
#SBATCH --time=20:00:00
#SBATCH --output=%x_%j.out

uv run python -u build_dataset.py config_audiocite_tts.yaml