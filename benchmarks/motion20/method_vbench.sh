#!/bin/bash
#SBATCH --job-name=ved-score
#SBATCH --partition=acc
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=5
#SBATCH --mem=48G
#SBATCH --time=02:30:00
set -eu
umask 077
v=$1
e=$2
work=$3
shift 3
export HOME="$e/offline" PYTHONPATH="$e/env:$v:$PWD/agentlab/media" VBENCH_CACHE_DIR="$e/weights" TORCH_HOME="$e/weights"
export PATH="$e/bin:$PATH" LD_LIBRARY_PATH="$e/lib:${LD_LIBRARY_PATH:-}"
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
.venv/bin/python -u "$v/benchmarks/motion20/evaluate_official.py" "$e/src" "$work/manifest.json" "$work" "$@"
