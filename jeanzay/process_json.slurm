#!/bin/bash
#SBATCH --job-name=process-json-v100-cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16          # nombre de threads Python
#SBATCH --hint=nomultithread
#SBATCH --time=02:00:00
#SBATCH --output=./logs_slurm/job_%j.out
#SBATCH --error=./logs_slurm/job_%j.err
#SBATCH --account=bbo@v100          # compte pour partition V100

module purge
module load cpuarch/amd             # module CPU sur Jean Zay

module purge
module load cpuarch/amd        # module CPU sur Jean Zay

set -x -e

export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK

# créer le dossier logs si nécessaire
mkdir -p ./logs_slurm

# exécuter le script Python
uv run python -u process_json.py