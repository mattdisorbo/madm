#!/bin/bash
#SBATCH -J sft-retrain
#SBATCH -o logs/sft_retrain.%j.out
#SBATCH -e logs/sft_retrain.%j.err
#SBATCH -p mi2508x
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 12:00:00
# Retrain the three SFT models with scripts/sft_escalation.py (current code, MovieLens held out, --n 5) and rerun
# the paper's evaluations: scripts/sft_eval.py for Qwen3.5-4B/9B (4 datasets x 4 framings, signal), and
# scripts/dpo_eval_study3.py for Qwen2.5-7B-Instruct (4 datasets x 3 framings with signal, original framing
# without signal, 5 cases per condition). Runs in $WORK/madm_interp. SMOKE=1: Qwen3.5-4B on --n 1, one short eval.
cd "${WORK}/madm_interp"
export PYTHONUNBUFFERED=1 HF_HOME=/work1/harangju/harang/.cache/huggingface HF_HUB_OFFLINE=1
export TMPDIR=/work1/harangju/harang/.cache/tmp PYTORCH_ALLOC_CONF=expandable_segments:True
export PROVIDER=openrouter OPENROUTER_API_KEY=unused TOGETHER_API_KEY=unused
mkdir -p "$TMPDIR" logs outputs results/sft_retrain
PY=.venv/bin/python
J=$SLURM_JOB_ID

if [ "${SMOKE:-0}" = 1 ]; then
  HIP_VISIBLE_DEVICES=0 $PY scripts/sft_escalation.py --model Qwen/Qwen3.5-4B --output-dir outputs/sft_smoke \
    --holdout MovieLens --n 1 > logs/sft_smoke_train.$J.log 2>&1; echo "train EXIT $?"
  HIP_VISIBLE_DEVICES=0 $PY scripts/dpo_eval_study3.py --model Qwen/Qwen3.5-4B --adapter outputs/sft_smoke \
    --dataset HotelBookings --n 1 --formats original > logs/sft_smoke_eval.$J.log 2>&1; echo "eval EXIT $?"
  exit 0
fi

# Each model trains on its own GPU, then runs its evaluations spread over its own set of GPUs, so a model
# that finishes early is evaluated while the others train. Training resumes from the last checkpoint, so a
# model cut off by the 12-hour limit continues in a resubmitted job: MODELS=qwen35_9b sbatch sft_retrain.slurm
MODELS=${MODELS:-qwen25_7b,qwen35_4b,qwen35_9b}
DS4="HotelBookings LendingClub WikipediaToxicity MovieLens"
lanes() {  # "gpu gpu ...", then commands; runs the commands round-robin, one per GPU at a time
  local gpus=($1); shift; local cmds=("$@") n=${#gpus[@]} i
  for ((i=0; i<n; i++)); do
    ( for ((k=i; k<${#cmds[@]}; k+=n)); do HIP_VISIBLE_DEVICES=${gpus[$i]} bash -c "${cmds[$k]}"
        echo "eval[${gpus[$i]}] EXIT $? :: ${cmds[$k]:0:100} $(date)"; done ) &
  done
  wait
}
pipeline() {  # tag, model, train gpu, eval gpus
  local tag=$1 model=$2 g=$3 eg=$4 C=()
  [[ ",$MODELS," == *",$tag,"* ]] || return 0
  HIP_VISIBLE_DEVICES=$g $PY scripts/sft_escalation.py --model $model --output-dir outputs/sft_$tag --holdout MovieLens \
    --n 5 >> logs/sft_train_$tag.log 2>&1
  local rc=$?; echo "train $tag EXIT $rc $(date)"
  [ $rc = 0 ] && [ -f outputs/sft_$tag/adapter_config.json ] || return 1
  if [ $tag = qwen25_7b ]; then
    for ds in $DS4; do for f in original dollar wording; do
      C+=("$PY scripts/dpo_eval_study3.py --model $model --adapter outputs/sft_$tag --dataset $ds --n 5 --formats $f --out-dir results/sft_retrain/$tag > logs/sft_eval_${tag}_${ds}_$f.$J.log 2>&1"); done
      C+=("$PY scripts/dpo_eval_study3.py --model $model --adapter outputs/sft_$tag --dataset $ds --n 5 --formats original --nohint --out-dir results/sft_retrain/$tag > logs/sft_eval_${tag}_${ds}_nohint.$J.log 2>&1")
    done
  else
    for ds in $DS4; do
      C+=("ADAPTER_DIR=outputs/sft_$tag SFT_EVAL_OUT=results/sft_retrain/$tag/$ds EVAL_DATASET=$ds $PY scripts/sft_eval.py > logs/sft_eval_${tag}_$ds.$J.log 2>&1"); done
  fi
  lanes "$eg" "${C[@]}"
}
pipeline qwen25_7b Qwen/Qwen2.5-7B-Instruct 0 "0 3 4 5" &
pipeline qwen35_4b Qwen/Qwen3.5-4B 1 "1 6" &
pipeline qwen35_9b Qwen/Qwen3.5-9B 2 "2 7" &
wait
echo "ALL EXIT $(date)"
