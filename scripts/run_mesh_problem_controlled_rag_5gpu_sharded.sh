#!/usr/bin/env bash
set -euo pipefail

# Run the controlled MeSH/Problems RAG ablation with one worker per GPU.
# Related retrieval uses query MeSH/Problems as an oracle control, so this run is
# for "does related evidence help?" and not for final no-leakage Vision-RAG.

RUN_NAME="${RUN_NAME:-mesh_problem_controlled_rag_5gpu}"
GPU_IDS="${GPU_IDS:-1,2,3,4,6}"
LLM_PY="${LLM_PY:-/root/miniconda3/envs/llm_rag/bin/python}"
BASE_PY="${BASE_PY:-python}"

DATA_CSV="${DATA_CSV:-outputs/production/preprocessed/indiana_paired_samples_chexbert.csv}"
SPLIT_CSV="${SPLIT_CSV:-outputs/production/splits/split_seed_0.csv}"
SPLIT_CONFIG="${SPLIT_CONFIG:-configs/split/stratified_70_30.yaml}"
GENERATOR_CONFIG="${GENERATOR_CONFIG:-configs/models/medgemma_real.yaml}"
RETRIEVAL_CONFIG="${RETRIEVAL_CONFIG:-configs/retrieval/mesh_problem_oracle.yaml}"
STYLE_PROFILE_PATH="${STYLE_PROFILE_PATH:-configs/prompts/common_baseline_rag_style_profile.txt}"
PROMPT_VERSION="${PROMPT_VERSION:-common_baseline_rag_mesh_problem_oracle_v1}"

TOP_K="${TOP_K:-5}"
SEED="${SEED:-0}"
MAX_INFERENCE_SAMPLES="${MAX_INFERENCE_SAMPLES:-}"
CREATE_SPLIT="${CREATE_SPLIT:-auto}"
BUILD_RAG_DB="${BUILD_RAG_DB:-1}"
RUN_SIX_EXPERIMENTS="${RUN_SIX_EXPERIMENTS:-1}"
RUN_FINAL="${RUN_FINAL:-1}"

WORK_ROOT="${WORK_ROOT:-outputs/${RUN_NAME}}"
LOG_ROOT="${LOG_ROOT:-logs/${RUN_NAME}}"
RAG_DIR="${RAG_DIR:-${WORK_ROOT}/rag}"
SHARDS_DIR="${WORK_ROOT}/split_shards"
CONFIG_DIR="${WORK_ROOT}/configs"
EXPERIMENTS_DIR="${WORK_ROOT}/experiments"
FINAL_DIR="${WORK_ROOT}/final_rag_vs_no_rag"

IFS=',' read -r -a GPU_ARRAY <<< "${GPU_IDS}"
NUM_SHARDS="${NUM_SHARDS:-${#GPU_ARRAY[@]}}"

mkdir -p "${WORK_ROOT}" "${LOG_ROOT}" "${RAG_DIR}" "${SHARDS_DIR}" "${CONFIG_DIR}" "${EXPERIMENTS_DIR}" "${FINAL_DIR}"

echo "RUN_NAME=${RUN_NAME}"
echo "GPU_IDS=${GPU_IDS}"
echo "NUM_SHARDS=${NUM_SHARDS}"
echo "SPLIT_CSV=${SPLIT_CSV}"
echo "RAG_DIR=${RAG_DIR}"
echo "WORK_ROOT=${WORK_ROOT}"
echo "LOG_ROOT=${LOG_ROOT}"

if [[ "${CREATE_SPLIT}" == "1" || ( "${CREATE_SPLIT}" == "auto" && ! -f "${SPLIT_CSV}" ) ]]; then
  echo
  echo "========== [START] create_production_split =========="
  "${BASE_PY}" -u scripts/02_create_stratified_split.py \
    --data_csv "${DATA_CSV}" \
    --config "${SPLIT_CONFIG}" \
    --out_dir "$(dirname "${SPLIT_CSV}")" \
    2>&1 | tee "${LOG_ROOT}/create_production_split.log"
  echo "========== [DONE] create_production_split =========="
fi

if [[ "${BUILD_RAG_DB}" == "1" ]]; then
  echo
  echo "========== [START] build_mesh_problem_support_db =========="
  PYTHONPATH=src "${LLM_PY}" -u scripts/03_build_support_database.py \
    --split_csv "${SPLIT_CSV}" \
    --config "${RETRIEVAL_CONFIG}" \
    --out_dir "${RAG_DIR}" \
    2>&1 | tee "${LOG_ROOT}/build_mesh_problem_support_db.log"
  echo "========== [DONE] build_mesh_problem_support_db =========="
fi

echo
echo "========== [START] create_inference_shards =========="
SHARD_CMD=(
  "${BASE_PY}" -u scripts/19_create_split_shards.py
  --split_csv "${SPLIT_CSV}"
  --out_dir "${SHARDS_DIR}"
  --num_shards "${NUM_SHARDS}"
  --seed "${SEED}"
)
if [[ -n "${MAX_INFERENCE_SAMPLES}" ]]; then
  SHARD_CMD+=(--max_inference_samples "${MAX_INFERENCE_SAMPLES}")
fi
"${SHARD_CMD[@]}" 2>&1 | tee "${LOG_ROOT}/create_inference_shards.log"
echo "========== [DONE] create_inference_shards =========="

run_sharded_experiment() {
  local experiment_name="$1"
  local task_type="$2"
  local rag_mode="$3"
  local runner_script="$4"
  local root_dir="$5"

  echo
  echo "========== [START] ${experiment_name} (${rag_mode}/${task_type}) =========="
  mkdir -p "${root_dir}"

  local pids=()
  for shard_idx in $(seq 0 $((NUM_SHARDS - 1))); do
    local gpu="${GPU_ARRAY[$shard_idx]}"
    local shard_split="${SHARDS_DIR}/split_shard_${shard_idx}.csv"
    local shard_out="${root_dir}/shard_${shard_idx}"
    local shard_cfg="${CONFIG_DIR}/${experiment_name}_shard_${shard_idx}.yaml"
    local shard_log="${LOG_ROOT}/${experiment_name}_shard_${shard_idx}_gpu_${gpu}.log"

    "${BASE_PY}" -u scripts/21_write_experiment_config.py \
      --experiment_name "${experiment_name}" \
      --task_type "${task_type}" \
      --rag_mode "${rag_mode}" \
      --split_csv "${shard_split}" \
      --generator_config "${GENERATOR_CONFIG}" \
      --retrieval_config "${RETRIEVAL_CONFIG}" \
      --rag_dir "${RAG_DIR}" \
      --out_dir "${shard_out}" \
      --config_out "${shard_cfg}" \
      --top_k "${TOP_K}" \
      --seed "${SEED}" \
      --prompt_version "${PROMPT_VERSION}" \
      --style_profile_path "${STYLE_PROFILE_PATH}" > "${LOG_ROOT}/${experiment_name}_write_config_shard_${shard_idx}.log" 2>&1

    echo "[launch] ${experiment_name} shard=${shard_idx}/${NUM_SHARDS} gpu=${gpu} log=${shard_log}"
    CUDA_VISIBLE_DEVICES="${gpu}" \
    PYTHONPATH=src \
    TOKENIZERS_PARALLELISM=false \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
      "${LLM_PY}" -u "${runner_script}" --config "${shard_cfg}" > "${shard_log}" 2>&1 &
    pids+=("$!")
  done

  local failed=0
  for pid in "${pids[@]}"; do
    if ! wait "${pid}"; then
      failed=1
    fi
  done
  if [[ "${failed}" != "0" ]]; then
    echo "[ERROR] ${experiment_name} failed. Check ${LOG_ROOT}/${experiment_name}_shard_* logs." >&2
    return 1
  fi

  "${BASE_PY}" -u scripts/20_merge_prediction_shards.py \
    --shards_dir "${root_dir}" \
    --out_csv "${root_dir}/predictions.csv" \
    2>&1 | tee "${LOG_ROOT}/${experiment_name}_merge.log"
  echo "========== [DONE] ${experiment_name} =========="
}

if [[ "${RUN_SIX_EXPERIMENTS}" == "1" ]]; then
  run_sharded_experiment "image_only_localization" "localization" "image_only" "scripts/04_run_baseline_experiments.py" "${EXPERIMENTS_DIR}/image_only_localization"
  run_sharded_experiment "image_only_impression" "impression" "image_only" "scripts/04_run_baseline_experiments.py" "${EXPERIMENTS_DIR}/image_only_impression"
  run_sharded_experiment "unrelated_rag_localization" "localization" "unrelated" "scripts/04_run_baseline_experiments.py" "${EXPERIMENTS_DIR}/unrelated_rag_localization"
  run_sharded_experiment "unrelated_rag_impression" "impression" "unrelated" "scripts/04_run_baseline_experiments.py" "${EXPERIMENTS_DIR}/unrelated_rag_impression"
  run_sharded_experiment "related_rag_localization" "localization" "related" "scripts/04_run_baseline_experiments.py" "${EXPERIMENTS_DIR}/related_rag_localization"
  run_sharded_experiment "related_rag_impression" "impression" "related" "scripts/04_run_baseline_experiments.py" "${EXPERIMENTS_DIR}/related_rag_impression"
fi

if [[ "${RUN_FINAL}" == "1" ]]; then
  run_sharded_experiment "final_rag_vs_no_rag" "impression" "related" "scripts/07_run_final_rag_experiment.py" "${FINAL_DIR}"
fi

echo
echo "========== SUMMARY =========="
echo "work_root: ${WORK_ROOT}"
echo "logs: ${LOG_ROOT}"
echo "six experiments: ${EXPERIMENTS_DIR}"
echo "final paired: ${FINAL_DIR}/predictions.csv"
