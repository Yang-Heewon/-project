#!/usr/bin/env bash
set -euo pipefail

# Iterative TextGrad-style prompt update loop.
# It keeps MedGemma weights fixed, updates only STYLE_PROFILE text, and accepts prompts
# only through the lesion-preservation gate.
#
# Example:
#   RUN_NAME=textgrad_dev100_epochs \
#   MEDGEMMA_GPU_IDS=2,4,6 \
#   CRITIC_GPU_IDS=1,3 \
#   DEV_SET_SIZE=100 \
#   MAX_EPOCHS=4 \
#   bash scripts/run_textgrad_dev100_prompt_epochs.sh

RUN_NAME="${RUN_NAME:-textgrad_dev100_epochs_$(date +%Y%m%d_%H%M%S)}"
MEDGEMMA_GPU_IDS="${MEDGEMMA_GPU_IDS:-2,4,6}"
CRITIC_GPU_IDS="${CRITIC_GPU_IDS:-1,3}"
LLM_PY="${LLM_PY:-/root/miniconda3/envs/llm_rag/bin/python}"
BASE_PY="${BASE_PY:-python}"
SPLIT_CSV="${SPLIT_CSV:-outputs/production/splits/split_seed_0.csv}"
GENERATOR_CONFIG="${GENERATOR_CONFIG:-configs/models/medgemma_real.yaml}"
CRITIC_CONFIG="${CRITIC_CONFIG:-configs/models/qwen35_9b_critic.yaml}"
OUT_ROOT="${OUT_ROOT:-outputs/${RUN_NAME}}"
LOG_ROOT="${LOG_ROOT:-logs/${RUN_NAME}}"
DEV_SET_SIZE="${DEV_SET_SIZE:-100}"
DEV_ABNORMAL_FRACTION="${DEV_ABNORMAL_FRACTION:-0.65}"
SEED="${SEED:-2026}"
MAX_EPOCHS="${MAX_EPOCHS:-4}"
MARGIN="${MARGIN:-0.05}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-256}"
MAX_CRITIC_CASES="${MAX_CRITIC_CASES:-3}"
STOP_ON_PASS="${STOP_ON_PASS:-1}"
FORCE_RERUN="${FORCE_RERUN:-0}"
INITIAL_STYLE_FILE="${INITIAL_STYLE_FILE:-}"
BASE_STYLE_FILE="${BASE_STYLE_FILE:-}"

IFS=',' read -ra MEDGEMMA_ARRAY <<< "${MEDGEMMA_GPU_IDS}"
NUM_MEDGEMMA_SHARDS="${#MEDGEMMA_ARRAY[@]}"
DEV_DIR="${OUT_ROOT}/dev_set"
STYLE_DIR="${OUT_ROOT}/styles"
DEV_CSV="${DEV_DIR}/dev${DEV_SET_SIZE}_split.csv"
mkdir -p "${OUT_ROOT}" "${LOG_ROOT}" "${DEV_DIR}" "${STYLE_DIR}"

if [[ -z "${INITIAL_STYLE_FILE}" && -f "outputs/textgrad_dev100_gpu3_critic2/critic_prompt_rewrite/optimized_style_profile.txt" ]]; then
  INITIAL_STYLE_FILE="outputs/textgrad_dev100_gpu3_critic2/critic_prompt_rewrite/optimized_style_profile.txt"
fi

echo "RUN_NAME=${RUN_NAME}"
echo "MEDGEMMA_GPU_IDS=${MEDGEMMA_GPU_IDS}"
echo "CRITIC_GPU_IDS=${CRITIC_GPU_IDS}"
echo "NUM_MEDGEMMA_SHARDS=${NUM_MEDGEMMA_SHARDS}"
echo "DEV_SET_SIZE=${DEV_SET_SIZE}"
echo "MAX_EPOCHS=${MAX_EPOCHS}"
echo "STOP_ON_PASS=${STOP_ON_PASS}"
echo "OUT_ROOT=${OUT_ROOT}"
echo "LOG_ROOT=${LOG_ROOT}"
echo "INITIAL_STYLE_FILE=${INITIAL_STYLE_FILE:-builtin_default}"

if [[ ! -f "${SPLIT_CSV}" ]]; then
  echo "[ERROR] Missing split CSV: ${SPLIT_CSV}"
  exit 2
fi

"${BASE_PY}" -u scripts/16_create_textgrad_dev_set.py \
  --split_csv "${SPLIT_CSV}" \
  --out_csv "${DEV_CSV}" \
  --sample_size "${DEV_SET_SIZE}" \
  --abnormal_fraction "${DEV_ABNORMAL_FRACTION}" \
  --seed "${SEED}" \
  2>&1 | tee "${LOG_ROOT}/create_dev_set.log"

make_initial_style() {
  local out_file="$1"
  if [[ -n "${INITIAL_STYLE_FILE}" && -f "${INITIAL_STYLE_FILE}" ]]; then
    cp "${INITIAL_STYLE_FILE}" "${out_file}"
  else
    printf '%s\n' \
      'You are a careful chest X-ray assistant.' \
      'Use only the provided frontal and lateral images.' \
      'Generate clinically faithful chest X-ray outputs.' \
      'Do not suppress visible abnormalities to make the report sound normal or cleaner.' \
      'Preserve CheXbert/CheXpert 14-label abnormal findings and lesion/anatomy consistency.' \
      'If an abnormality is visible, keep it in the lesion evidence even when the final impression is concise.' \
      'Avoid inventing findings not supported by the image.' \
      > "${out_file}"
  fi
}

run_preservation_pass() {
  local pass_name="$1"
  local candidate_style_file="$2"
  local pass_root="${OUT_ROOT}/${pass_name}"
  local merged_summary="${pass_root}/merged/sample_metric_summary.json"
  mkdir -p "${pass_root}/shards"

  if [[ "${FORCE_RERUN}" != "1" && -f "${merged_summary}" ]]; then
    echo "[SKIP] ${pass_name} already exists: ${merged_summary}"
    return 0
  fi

  echo
  echo "========== [START] ${pass_name} =========="
  echo "candidate_style_file=${candidate_style_file}"

  local pids=()
  for idx in "${!MEDGEMMA_ARRAY[@]}"; do
    local gpu="${MEDGEMMA_ARRAY[$idx]}"
    local shard_dir="${pass_root}/shards/shard_${idx}"
    local log_file="${LOG_ROOT}/${pass_name}_shard_${idx}_gpu_${gpu}.log"
    mkdir -p "${shard_dir}"
    echo "[launch] ${pass_name} shard=${idx}/${NUM_MEDGEMMA_SHARDS} gpu=${gpu} log=${log_file}"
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
      "${LLM_PY}" -u scripts/12_sample_prompt_preservation_ttest.py \
        --split_csv "${DEV_CSV}" \
        --generator_config "${GENERATOR_CONFIG}" \
        --out_dir "${shard_dir}" \
        --use_all_inference \
        --num_shards "${NUM_MEDGEMMA_SHARDS}" \
        --shard_index "${idx}" \
        --skip_html \
        --margin "${MARGIN}" \
        --max_new_tokens "${MAX_NEW_TOKENS}" \
        --candidate_style_file "${candidate_style_file}" \
        "${style_args[@]}"
    ) 2>&1 | tee "${log_file}" &
    pids+=("$!")
  done

  local status=0
  for pid in "${pids[@]}"; do
    if ! wait "${pid}"; then
      status=1
    fi
  done
  if [[ "${status}" != "0" ]]; then
    echo "[ERROR] ${pass_name}: at least one shard failed. Check ${LOG_ROOT}/${pass_name}_shard_* logs."
    exit "${status}"
  fi

  "${BASE_PY}" -u scripts/13_merge_prompt_preservation_shards.py \
    --shards_dir "${pass_root}/shards" \
    --out_dir "${pass_root}/merged" \
    --margin "${MARGIN}" \
    2>&1 | tee "${LOG_ROOT}/${pass_name}_merge.log"
  echo "========== [DONE] ${pass_name} =========="
}

rewrite_next_style() {
  local epoch_idx="$1"
  local current_style="$2"
  local pass_name
  pass_name=$(printf 'epoch_%02d_candidate' "${epoch_idx}")
  local next_idx=$((epoch_idx + 1))
  local next_style
  next_style=$(printf '%s/epoch_%02d_style_profile.txt' "${STYLE_DIR}" "${next_idx}")
  local rewrite_dir
  rewrite_dir=$(printf '%s/rewrite_epoch_%02d_to_%02d' "${OUT_ROOT}" "${epoch_idx}" "${next_idx}")
  local log_file
  log_file=$(printf '%s/rewrite_epoch_%02d_to_%02d.log' "${LOG_ROOT}" "${epoch_idx}" "${next_idx}")

  if [[ "${FORCE_RERUN}" != "1" && -f "${next_style}" ]]; then
    echo "[SKIP] rewrite epoch ${epoch_idx}->${next_idx} already exists: ${next_style}"
    return 0
  fi

  mkdir -p "${rewrite_dir}"
  echo
  echo "========== [START] rewrite epoch ${epoch_idx} -> ${next_idx} =========="
  (
    export CUDA_VISIBLE_DEVICES="${CRITIC_GPU_IDS}"
    export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
    export PYTHONPATH=src
    export TOKENIZERS_PARALLELISM=false
    "${LLM_PY}" -u scripts/17_rewrite_prompt_with_qwen_critic.py \
      --critic_config "${CRITIC_CONFIG}" \
      --predictions_csv "${OUT_ROOT}/${pass_name}/merged/sample_predictions.csv" \
      --scores_csv "${OUT_ROOT}/${pass_name}/merged/sample_lesion_scores.csv" \
      --metric_summary_json "${OUT_ROOT}/${pass_name}/merged/sample_metric_summary.json" \
      --style_profile_file "${current_style}" \
      --out_dir "${rewrite_dir}" \
      --max_cases "${MAX_CRITIC_CASES}"
  ) 2>&1 | tee "${log_file}"
  cp "${rewrite_dir}/optimized_style_profile.txt" "${next_style}"
  echo "========== [DONE] rewrite epoch ${epoch_idx} -> ${next_idx} =========="
}

gate_passed() {
  local summary_path="$1"
  "${BASE_PY}" -c 'import json,sys; d=json.load(open(sys.argv[1])); print("1" if d["lesion_preservation_gate"].get("lesion_preservation_pass") else "0")' "${summary_path}"
}

print_epoch_gate() {
  local summary_path="$1"
  "${BASE_PY}" -c 'import json,math,sys; d=json.load(open(sys.argv[1])); g=d["lesion_preservation_gate"]; f=lambda x: float("nan") if x is None else float(x); print("candidate_mean={:.6f} baseline_mean={:.6f} delta={:.6f} noninferiority_p={:.6f} pass={} reason={}".format(f(g.get("candidate_mean")), f(g.get("baseline_mean")), f(g.get("mean_delta_candidate_minus_baseline")), f(g.get("noninferiority_pvalue")), g.get("lesion_preservation_pass"), g.get("reason")))' "${summary_path}"
}

make_initial_style "${STYLE_DIR}/epoch_00_style_profile.txt"
current_style="${STYLE_DIR}/epoch_00_style_profile.txt"

for ((epoch=0; epoch<=MAX_EPOCHS; epoch++)); do
  pass_name=$(printf 'epoch_%02d_candidate' "${epoch}")
  run_preservation_pass "${pass_name}" "${current_style}"
  summary_path="${OUT_ROOT}/${pass_name}/merged/sample_metric_summary.json"
  print_epoch_gate "${summary_path}"

  if [[ "$(gate_passed "${summary_path}")" == "1" && "${STOP_ON_PASS}" == "1" ]]; then
    echo "[STOP] lesion-preservation gate passed at epoch ${epoch}."
    break
  fi

  if [[ "${epoch}" -eq "${MAX_EPOCHS}" ]]; then
    break
  fi

  rewrite_next_style "${epoch}" "${current_style}"
  next_idx=$((epoch + 1))
  current_style=$(printf '%s/epoch_%02d_style_profile.txt' "${STYLE_DIR}" "${next_idx}")
done

"${BASE_PY}" -u scripts/18_select_best_textgrad_epoch.py \
  --run_root "${OUT_ROOT}" \
  --out_dir "${OUT_ROOT}/epoch_summary" \
  2>&1 | tee "${LOG_ROOT}/select_best_epoch.log"

echo
echo "========== SUMMARY =========="
echo "dev set: ${DEV_CSV}"
echo "logs: ${LOG_ROOT}"
echo "epoch summary: ${OUT_ROOT}/epoch_summary/textgrad_epoch_summary.csv"
echo "best report: ${OUT_ROOT}/epoch_summary/best_epoch_report.json"
echo "best style: ${OUT_ROOT}/epoch_summary/best_style_profile.txt"
