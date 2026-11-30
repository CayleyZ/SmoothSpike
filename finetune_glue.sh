#!/usr/bin/env bash
set -euo pipefail

# One-click single-GPU sequential GLUE finetuning script for Spikingformer + SmoothSpike (T=4).
# Usage:
#   bash finetune_glue.sh                         # Run all 8 GLUE tasks sequentially on 1 GPU
#   bash finetune_glue.sh cola mrpc               # Run selected GLUE task(s) only
#   CUDA_VISIBLE_DEVICES=1 bash finetune_glue.sh  # Override GPU index

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"
MODEL_NAME_OR_PATH="${MODEL_NAME_OR_PATH:-${SCRIPT_DIR}/tokenizer_files}"
PRETRAINED_CHECKPOINT="${PRETRAINED_CHECKPOINT:-${SCRIPT_DIR}/checkpoints/smoothspike-bert-base}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${SCRIPT_DIR}/outputs/glue}"
LOG_DIR="${LOG_DIR:-${OUTPUT_ROOT}/logs}"

TIME_STEPS="${TIME_STEPS:-4}"
MAX_LENGTH="${MAX_LENGTH:-128}"
TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-32}"
GRAD_ACCUM_STEPS="${GRAD_ACCUM_STEPS:-1}"
SEED="${SEED:-42}"
CHECKPOINTING_STEPS="${CHECKPOINTING_STEPS:-}"

if [ ! -d "${PRETRAINED_CHECKPOINT}" ]; then
  echo "Error: Pretrained checkpoint directory not found: ${PRETRAINED_CHECKPOINT}" >&2
  echo "Download it first (see README.md) or set PRETRAINED_CHECKPOINT=/path/to/checkpoint." >&2
  exit 1
fi

mkdir -p "${OUTPUT_ROOT}" "${LOG_DIR}"

if [ "$#" -gt 0 ]; then
  TASKS=("$@")
else
  TASKS=(mnli qqp qnli sst2 cola stsb mrpc rte)
fi

run_task() {
  local task="$1"
  local epochs=""
  local eval_bs=""
  local lr=""
  local wd=""
  local scheduler=""
  local warmup=""

  case "${task}" in
    mnli|qqp)
      epochs=5
      eval_bs=8
      lr=2e-5
      wd=0.01
      scheduler=linear
      warmup=0
      ;;
    qnli|sst2)
      epochs=10
      eval_bs=8
      lr=2e-5
      wd=0.01
      scheduler=linear
      warmup=0
      ;;
    cola)
      epochs=20
      eval_bs=32
      lr=1.525885651285366e-5
      wd=0.0049297107744288625
      scheduler=cosine_with_restarts
      warmup=213
      ;;
    stsb)
      epochs=20
      eval_bs=32
      lr=5.3109158539780434e-5
      wd=0.0042442539229625474
      scheduler=linear
      warmup=359
      ;;
    mrpc)
      epochs=20
      eval_bs=32
      lr=6.630731873594795e-5
      wd=0.006020289041453321
      scheduler=linear
      warmup=68
      ;;
    rte)
      epochs=20
      eval_bs=32
      lr=5.973813391835012e-5
      wd=0.010614667504214576
      scheduler=linear
      warmup=43
      ;;
    *)
      echo "Error: Unsupported GLUE task '${task}'. Supported tasks: mnli qqp qnli sst2 cola stsb mrpc rte" >&2
      exit 1
      ;;
  esac

  local task_output_dir="${OUTPUT_ROOT}/${task}"
  local task_log_file="${LOG_DIR}/${task}.log"
  mkdir -p "${task_output_dir}"

  local cmd=(
    "${PYTHON_BIN}" "${SCRIPT_DIR}/finetune_spiking_rot.py"
    --task_name "${task}"
    --model_name_or_path "${MODEL_NAME_OR_PATH}"
    --pretrained_checkpoint "${PRETRAINED_CHECKPOINT}"
    --T "${TIME_STEPS}"
    --max_length "${MAX_LENGTH}"
    --per_device_train_batch_size "${TRAIN_BATCH_SIZE}"
    --per_device_eval_batch_size "${eval_bs}"
    --gradient_accumulation_steps "${GRAD_ACCUM_STEPS}"
    --learning_rate "${lr}"
    --weight_decay "${wd}"
    --lr_scheduler_type "${scheduler}"
    --num_warmup_steps "${warmup}"
    --num_train_epochs "${epochs}"
    --seed "${SEED}"
    --output_dir "${task_output_dir}"
  )

  if [ -n "${CHECKPOINTING_STEPS}" ]; then
    cmd+=(--checkpointing_steps "${CHECKPOINTING_STEPS}")
  fi

  echo "================================================================================"
  echo "[SmoothSpike GLUE] Task: ${task} | GPU: ${CUDA_VISIBLE_DEVICES} | T=${TIME_STEPS}"
  echo "  epochs=${epochs}, eval_bs=${eval_bs}, lr=${lr}, wd=${wd}, scheduler=${scheduler}, warmup=${warmup}, seed=${SEED}"
  echo "  output_dir=${task_output_dir}"
  echo "  log_file=${task_log_file}"
  echo "================================================================================"

  "${cmd[@]}" 2>&1 | tee "${task_log_file}"
}

for task in "${TASKS[@]}"; do
  run_task "${task}"
done

echo "All requested GLUE finetuning tasks completed: ${TASKS[*]}"
