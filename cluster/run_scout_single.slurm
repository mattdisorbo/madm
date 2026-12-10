#!/bin/bash
#SBATCH -J madm-scout
#SBATCH -o logs/scout_%x.%j.out
#SBATCH -e logs/scout_%x.%j.err
#SBATCH -p mi2508x
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 04:00:00

cd "${WORK}/madm"
source .venv/bin/activate
export PYTHONUNBUFFERED=1
export HF_HOME=/work1/harangju/harang/.cache/huggingface
export UV_CACHE_DIR=/work1/harangju/harang/.cache/uv
export PIP_CACHE_DIR=/work1/harangju/harang/.cache/pip
export TMPDIR=/work1/harangju/harang/.cache/tmp
mkdir -p "$UV_CACHE_DIR" "$PIP_CACHE_DIR" "$TMPDIR"

export PROVIDER=local
export MODEL="meta-llama/Llama-4-Scout-17B-16E-Instruct"
export QUANTIZE_4BIT=1
export N_PER_CONDITION=250
export WORKERS=1
export CUDA_VISIBLE_DEVICES=0

# DATASET and NOHINT are passed via environment
echo "========== $DATASET (nohint=$NOHINT) at $(date) =========="
python scripts/study3.py
echo "========== DONE at $(date) =========="
