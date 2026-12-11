#!/bin/bash
#SBATCH -J interp-controls
#SBATCH -o logs/interp_controls.%j.out
#SBATCH -e logs/interp_controls.%j.err
#SBATCH -p mi2508x
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 12:00:00
# Controls for the Qwen3.5-4B interpretability pilot (scripts/interp_pilot.py), one process per GPU:
#   GPU 0-2  random-direction steering controls (same layer and norm as the pilot direction), pilot cases
#   GPU 3-6  Qwen3.5-4B cases 20-79 per condition, one dataset each: forward, generate, and steering with
#            the pilot's direction (fitted on pilot cases only, so these cases are held out)
#   GPU 7    Qwen3.5-9B (regenerated Turn 1, three datasets), 20 cases per condition: full pipeline
# MODE=smoke runs each with a handful of prompts into results/interp/smoke_*, one after another on GPU 0
# (the devel node has a single GPU). Full mode needs a node with 8 GPUs (mi2508x).
cd "${WORK}/madm_interp"
export PYTHONUNBUFFERED=1 HF_HOME=/work1/harangju/harang/.cache/huggingface HF_HUB_OFFLINE=1
export TMPDIR=/work1/harangju/harang/.cache/tmp
mkdir -p "$TMPDIR" logs
P=results/interp/qwen35_4b_pilot
if [ "${MODE:-full}" = smoke ]; then BG=""; L="--limit 16"; PFX=results/interp/smoke_; A="-2,2"; else BG=1; L=""; PFX=results/interp/; A="-2,-1,1,2"; fi
run() { local gpu=$1 log=$2; shift 2; [ "${MODE:-full}" = smoke ] && gpu=0; HIP_VISIBLE_DEVICES=$gpu .venv/bin/python scripts/interp_pilot.py --batch 64 "$@" > logs/controls_${SLURM_JOB_ID}_$log.log 2>&1; echo "$log exit $?"; }
if [ "${MODE:-full}" = smoke ]; then RP=${PFX}random; mkdir -p $RP; cp $P/steer_meta.json $P/steer_direction.npy $RP/; else RP=$P; fi
for s in 1 2 3; do run $((s-1)) random$s --n 20 --out $RP --stages steer --direction-from $P --random-seed $s --steer-name steer_random$s --alphas=$A $L & [ -z "$BG" ] && wait; done
g=3; for ds in HotelBookings LendingClub WikipediaToxicity MovieLens; do
  run $g more_$ds --n 60 --case-start 20 --datasets $ds --out ${PFX}qwen35_4b_more/$ds --stages forward,generate,steer --direction-from $P --steer-name steer_pilotdir --alphas=$A $L &
  [ -z "$BG" ] && wait
  g=$((g+1)); done
run 7 qwen9b --model Qwen/Qwen3.5-9B --inputs results/interp_inputs/qwen9b --n 20 --out ${PFX}qwen35_9b --stages forward,generate,steer --alphas=-2,-1,0,1,2 $L &
wait
echo "ALL EXIT at $(date)"
