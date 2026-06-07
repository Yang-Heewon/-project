#!/usr/bin/env bash
set -euo pipefail

# Full-inference prompt-preservation runner that actually uses multiple GPUs.
# It launches one process per GPU, each process handles a disjoint shard.
# Example:
#   RUN_NAME=full_5gpu GPU_IDS=1,2,3,4,6 bash scripts/run_prompt_preservation_5gpu_sharded.sh

RUN_NAME="${RUN_NAME:-prompt_preservation_5gpu_$(date +%Y%m%d_%H%M%S)}"
GPU_IDS="${GPU_IDS:-1,2,3,4,6}"
LLM_PY="${LLM_PY:-/root/miniconda3/envs/llm_rag/bin/python}"
BASE_PY="${BASE_PY:-python}"
SPLIT_CSV="${SPLIT_CSV:-outputs/production/splits/split_seed_0.csv}"
GENERATOR_CONFIG="${GENERATOR_CONFIG:-configs/models/medgemma_real.yaml}"
OUT_ROOT="${OUT_ROOT:-outputs/${RUN_NAME}/prompt_preservation_5gpu}"
LOG_ROOT="${LOG_ROOT:-logs/${RUN_NAME}}"
MARGIN="${MARGIN:-0.05}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-256}"
BASE_STYLE_FILE="${BASE_STYLE_FILE:-}"
CANDIDATE_STYLE_FILE="${CANDIDATE_STYLE_FILE:-}"
CREATE_SPLIT="${CREATE_SPLIT:-1}"
CHEXBERT_MERGED="${CHEXBERT_MERGED:-outputs/production/preprocessed/indiana_paired_samples_chexbert.csv}"
PRODUCTION_SPLIT_DIR="${PRODUCTION_SPLIT_DIR:-outputs/production/splits}"

IFS=',' read -ra GPU_ARRAY <<< "${GPU_IDS}"
NUM_SHARDS="${#GPU_ARRAY[@]}"
mkdir -p "${OUT_ROOT}/shards" "${LOG_ROOT}" "${PRODUCTION_SPLIT_DIR}"

echo "RUN_NAME=${RUN_NAME}"
echo "GPU_IDS=${GPU_IDS}"
echo "NUM_SHARDS=${NUM_SHARDS}"
echo "OUT_ROOT=${OUT_ROOT}"
echo "LOG_ROOT=${LOG_ROOT}"
echo "SPLIT_CSV=${SPLIT_CSV}"
echo "CANDIDATE_STYLE_FILE=${CANDIDATE_STYLE_FILE:-builtin_preservation_style}"

if [[ "${CREATE_SPLIT}" == "1" ]]; then
  if [[ ! -f "${CHEXBERT_MERGED}" ]]; then
    echo "[ERROR] Missing ${CHEXBERT_MERGED}. Run one-click script once to create CheXbert merged labels."
    exit 2
  fi
  "${BASE_PY}" -u scripts/02_create_stratified_split.py \
    --data_csv "${CHEXBERT_MERGED}" \
    --config configs/split/stratified_70_30.yaml \
    --out_dir "${PRODUCTION_SPLIT_DIR}" \
    2>&1 | tee "${LOG_ROOT}/create_production_split.log"
fi

if [[ ! -f "${SPLIT_CSV}" ]]; then
  echo "[ERROR] Missing split CSV: ${SPLIT_CSV}"
  exit 2
fi

PIDS=()
for idx in "${!GPU_ARRAY[@]}"; do
  gpu="${GPU_ARRAY[$idx]}"
  shard_dir="${OUT_ROOT}/shards/shard_${idx}"
  log_file="${LOG_ROOT}/shard_${idx}_gpu_${gpu}.log"
  mkdir -p "${shard_dir}"
  echo "[launch] shard=${idx}/${NUM_SHARDS} gpu=${gpu} log=${log_file}"
  (
    export CUDA_VISIBLE_DEVICES="${gpu}"
    export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
    export PYTHONPATH=src
    export TOKENIZERS_PARALLELISM=false
    export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
    export MKL_NUM_THREADS="${MKL_NUM_THREADS:-4}"
    style_args=()
    if [[ -n "${BASE_STYLE_FILE}" ]]; then
      style_args+=(--base_style_file "${BASE_STYLE_FILE}")
    fi
    if [[ -n "${CANDIDATE_STYLE_FILE}" ]]; then
      style_args+=(--candidate_style_file "${CANDIDATE_STYLE_FILE}")
    fi
    "${LLM_PY}" -u scripts/12_sample_prompt_preservation_ttest.py \
      --split_csv "${SPLIT_CSV}" \
      --generator_config "${GENERATOR_CONFIG}" \
      --out_dir "${shard_dir}" \
      --use_all_inference \
      --num_shards "${NUM_SHARDS}" \
      --shard_index "${idx}" \
      --skip_html \
      --margin "${MARGIN}" \
      --max_new_tokens "${MAX_NEW_TOKENS}" \
      "${style_args[@]}"
  ) 2>&1 | tee "${log_file}" &
  PIDS+=("$!")
done

status=0
for pid in "${PIDS[@]}"; do
  if ! wait "${pid}"; then
    status=1
  fi
done

if [[ "${status}" != "0" ]]; then
  echo "[ERROR] at least one shard failed. Check ${LOG_ROOT}/shard_* logs."
  exit "${status}"
fi

echo "[merge] all shards completed"
"${BASE_PY}" -u scripts/13_merge_prompt_preservation_shards.py \
  --shards_dir "${OUT_ROOT}/shards" \
  --out_dir "${OUT_ROOT}/merged" \
  --margin "${MARGIN}" \
  2>&1 | tee "${LOG_ROOT}/merge.log"

echo

echo "========== SUMMARY =========="
echo "logs: ${LOG_ROOT}"
echo "merged metrics: ${OUT_ROOT}/merged/sample_metric_summary.json"
echo "merged scores: ${OUT_ROOT}/merged/sample_lesion_scores.csv"
echo "merged predictions: ${OUT_ROOT}/merged/sample_predictions.csv"
