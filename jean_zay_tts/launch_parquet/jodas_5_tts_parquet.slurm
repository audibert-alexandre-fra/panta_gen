#!/bin/bash
#SBATCH --job-name=jodas_5_parquet_tts
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:1
#SBATCH --time=20:00:00
#SBATCH --account=bbo@v100
#SBATCH --output=%x_%j.out

module purge
uv run python -u build_dataset.py config_jodas_5_tts.yaml

