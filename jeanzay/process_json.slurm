#!/bin/bash
#SBATCH --job-name=build-dataset-cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4    # adapte selon le nombre de threads que tu veux
#SBATCH --mem=32G               # mémoire totale, ajuste si besoin
#SBATCH --hint=nomultithread
#SBATCH --time=15:00:00
#SBATCH --output=./logs_slurm/job_%j.out
#SBATCH --error=./logs_slurm/job_%j.err
#SBATCH --account=oou@cpu       # partition CPU
#SBATCH --mail-type=BEGIN,FAIL,ABORT,END

module purge
module load cpuarch/amd        # module CPU sur Jean Zay

set -x -e

export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK

# créer le dossier logs si nécessaire
mkdir -p ./logs_slurm

# exécuter le script Python
uv run python -u process_json.py