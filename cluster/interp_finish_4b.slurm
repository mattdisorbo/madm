#!/bin/bash
#SBATCH -J interp-4b-finish
#SBATCH -o logs/interp_4b_finish.%j.out
#SBATCH -e logs/interp_4b_finish.%j.err
#SBATCH -p mi2508x
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 04:00:00
# Finishes the held-out steering that job 615997 left at its 12 h limit: MovieLens alpha 2 and
# WikipediaToxicity alphas -1, 1, 2. Forward and generate outputs already exist; results go to
# steer_pilotdir_b.csv and are concatenated with steer_pilotdir.csv in the analysis.
cd "${WORK}/madm_interp"
export PYTHONUNBUFFERED=1 HF_HOME=/work1/harangju/harang/.cache/huggingface HF_HUB_OFFLINE=1
export TMPDIR=/work1/harangju/harang/.cache/tmp
mkdir -p "$TMPDIR" logs
P=results/interp/qwen35_4b_pilot
M=results/interp/qwen35_4b_more
run() { local gpu=$1 log=$2; shift 2; HIP_VISIBLE_DEVICES=$gpu .venv/bin/python scripts/interp_pilot.py "$@" > logs/interp4b_${SLURM_JOB_ID}_$log.log 2>&1; echo "$log exit $? $(date)"; }
run 0 ml_a2 --batch 64 --n 60 --case-start 20 --datasets MovieLens --out $M/MovieLens --stages steer --direction-from $P --steer-name steer_pilotdir_b --alphas=2 &
g=1; for a in -1 1 2; do
  run $g wiki_a$a --batch 64 --n 60 --case-start 20 --datasets WikipediaToxicity --out $M/WikipediaToxicity --stages steer --direction-from $P --steer-name steer_pilotdir_b$a --alphas=$a &
  g=$((g+1)); done
wait
echo "ALL EXIT $(date)"
