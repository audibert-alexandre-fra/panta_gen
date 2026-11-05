#!/bin/bash
# To run once on a Jean Zay login node, from judge_tmp/: the compute nodes have no internet access
set -x -e

cd "$(dirname "$0")"
module purge
module load arch/a100

mkdir -p outputs logs_slurm
uv sync --frozen
.venv/bin/hf download Qwen/Qwen3-32B --local-dir models/Qwen3-32B
