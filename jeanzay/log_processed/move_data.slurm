#!/bin/bash
#SBATCH --job-name=ExtractTrain
#SBATCH --partition=archive         # partition qui peut accéder au STORE
#SBATCH --account=oou@cpu           # compte valide pour archive/cpu
#SBATCH --ntasks=1
#SBATCH --time=04:00:00
#SBATCH --output=%x_%j.out

# Crée le dossier de travail dans SCRATCH
mkdir -p $SCRATCH/train

# Copie tout le contenu du dossier train depuis le STORE vers SCRATCH
cp -r /lustre/fsstor/projects/rech/oou/commun/pretraining_data/Panta_v0/SpeechData/aligned/manual_transc/mls_french/train/* $SCRATCH/train/

# Optionnel : vérifier que les fichiers sont bien là
echo "Liste des fichiers copiés dans SCRATCH:"
ls -lh $SCRATCH/train