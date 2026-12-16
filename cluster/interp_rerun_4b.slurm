#!/bin/bash
#SBATCH -J interp-4b-rerun
#SBATCH -o logs/interp_4b_rerun.%j.out
#SBATCH -e logs/interp_4b_rerun.%j.err
#SBATCH -p mi2508x
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 12:00:00
# Rerun of the Qwen3.5-4B interpretability pilot and its controls on the clean LendingClub inputs (the first
# runs replayed the leaky LendingClub Turn 1; outputs moved to results/interp/_archive_lending_leaky). Same
# arguments as cluster/interp_pilot.slurm and cluster/interp_controls.slurm; the Qwen3.5-9B run had no
# LendingClub items and is not rerun.
cd "${WORK}/madm_interp"
export PYTHONUNBUFFERED=1 HF_HOME=/work1/harangju/harang/.cache/huggingface HF_HUB_OFFLINE=1
export TMPDIR=/work1/harangju/harang/.cache/tmp
mkdir -p "$TMPDIR" logs
P=results/interp/qwen35_4b_pilot
run() { local gpu=$1 log=$2; shift 2; HIP_VISIBLE_DEVICES=$gpu .venv/bin/python scripts/interp_pilot.py "$@" > logs/interp4b_${SLURM_JOB_ID}_$log.log 2>&1; echo "$log exit $? $(date)"; }
run 0 pilot --n 20 --out $P --stages forward,generate,steer
A="-2,-1,1,2"
for s in 1 2 3; do run $((s-1)) random$s --batch 64 --n 20 --out $P --stages steer --direction-from $P --random-seed $s --steer-name steer_random$s --alphas=$A & done
g=3; for ds in HotelBookings LendingClub WikipediaToxicity MovieLens; do
  run $g more_$ds --batch 64 --n 60 --case-start 20 --datasets $ds --out results/interp/qwen35_4b_more/$ds --stages forward,generate,steer --direction-from $P --steer-name steer_pilotdir --alphas=$A &
  g=$((g+1)); done
wait
echo "ALL EXIT $(date)"
