#!/bin/bash
#SBATCH --job-name=panta_instruct_parquet
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:1
#SBATCH --time=10:00:00
#SBATCH --account=bbo@v100
#SBATCH --output=%x_%j.out

module purge
# Run from jean_zay_instruct/: the parquet files are written in the current directory (one per dataset in the config),
# pictos in latent mode ([IMG] x 4 + [IMG_END] per picto), checked at the end of build_dataset.py
uv run python -u build_dataset.py config_instruct_pre_tokenize.yaml
