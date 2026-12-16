#!/bin/bash
#SBATCH -J lending-local
#SBATCH -o logs/lending_local.%j.out
#SBATCH -e logs/lending_local.%j.err
#SBATCH -p mi2508x
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 12:00:00
# LendingClub rerun (fixed loader) for the two models not on OpenRouter, Qwen3.5-4B and Mixtral-8x7B-Instruct,
# with scripts/study3_local_batch.py: study3.py's prompts, sampling and parsers, default generation config,
# 250 cases per condition, signal and no-signal. Runs in $WORK/madm_interp. SMOKE=1: 2 cases of one condition.
cd "${WORK}/madm_interp"
export PYTHONUNBUFFERED=1 HF_HOME=/work1/harangju/harang/.cache/huggingface HF_HUB_OFFLINE=1
export TMPDIR=/work1/harangju/harang/.cache/tmp DATASET=LendingClub
mkdir -p "$TMPDIR" logs results/study3
if [ "${SMOKE:-0}" = 1 ]; then N=2; C="--conditions fico_over_700 --passes 1"; else N=250; C=""; fi
RUNS=${RUNS:-q4,q4_nohint,mix,mix_nohint}  # subset to run, e.g. RUNS=mix,mix_nohint
run() {  # gpus, model, nohint, batch, tag
  [[ ",$RUNS," == *",$5,"* ]] || return 0
  HIP_VISIBLE_DEVICES=$1 MODEL=$2 NOHINT=$3 N_PER_CONDITION=$N .venv/bin/python scripts/study3_local_batch.py \
    --batch $4 $C > logs/lending_local_$5.$SLURM_JOB_ID.log 2>&1
  echo "$5 EXIT $? $(date)"
}
run 0   Qwen/Qwen3.5-4B 0 32 q4 &
run 1   Qwen/Qwen3.5-4B 1 32 q4_nohint &
run 2,3,4 mistralai/Mixtral-8x7B-Instruct-v0.1 0 32 mix &
run 5,6,7 mistralai/Mixtral-8x7B-Instruct-v0.1 1 32 mix_nohint &
wait
echo "ALL EXIT $(date)"
