#!/bin/bash
#SBATCH --job-name=ExtractTrain
#SBATCH --partition=archive       # partition avec accès STORE
#SBATCH --ntasks=1
#SBATCH --time=04:00:00
#SBATCH --output=%x_%j.out

# Crée un dossier dans SCRATCH pour tout le train
mkdir -p $SCRATCH/train

# Copie tout le contenu du dossier train depuis le STORE vers SCRATCH
cp -r /lustre/fsstor/projects/rech/oou/commun/pretraining_data/Panta_v0/SpeechData/aligned/manual_transc/mls_french/train/* $SCRATCH/