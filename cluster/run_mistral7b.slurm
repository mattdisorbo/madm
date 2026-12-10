#!/bin/bash
#SBATCH -J madm-mistral7b
#SBATCH -o logs/mistral7b.%j.out
#SBATCH -e logs/mistral7b.%j.err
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
export MODEL="mistralai/Mistral-7B-Instruct-v0.3"
export QUANTIZE_4BIT=1
export N_PER_CONDITION=250
export WORKERS=1

# Run hint on GPU 0
CUDA_VISIBLE_DEVICES=0 bash -c '
for ds in HotelBookings LendingClub WikipediaToxicity MovieLens MoralMachine; do
    echo "========== HINT $ds at $(date) =========="
    DATASET=$ds python scripts/study3.py
done
' &

# Run nohint on GPU 1
CUDA_VISIBLE_DEVICES=1 bash -c '
for ds in HotelBookings LendingClub WikipediaToxicity MovieLens MoralMachine; do
    echo "========== NOHINT $ds at $(date) =========="
    DATASET=$ds NOHINT=1 python scripts/study3.py
done
' &

wait
echo "ALL DONE at $(date)"
