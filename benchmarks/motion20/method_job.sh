#!/bin/bash
#SBATCH --job-name=ved-method
#SBATCH --partition=acc
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=5
#SBATCH --mem=48G
#SBATCH --time=01:30:00
set -eu
umask 077
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
export PYTHONPATH="$PWD/$1:$PWD/agentlab/media"
shift
exec .venv/bin/python -u "$@"
