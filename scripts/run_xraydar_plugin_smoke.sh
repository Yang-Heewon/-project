#!/usr/bin/env bash
set -euo pipefail

DATASET_ROOT="${DATASET_ROOT:-data/xraydar_sample}"
MAX_SAMPLES="${MAX_SAMPLES:-24}"
MAX_INFERENCE_SAMPLES="${MAX_INFERENCE_SAMPLES:-3}"

if [[ "${DOWNLOAD_DATA:-1}" == "1" || ! -f "${DATASET_ROOT}/label/xraydar_reports.csv" ]]; then
  python scripts/00_prepare_xraydar_sample.py \
    --dataset-root "${DATASET_ROOT}" \
    --max-samples "${MAX_SAMPLES}"
fi

python scripts/run_plugplay_e2e.py \
  --config configs/pipelines/xraydar_plugin_smoke.yaml \
  --max-inference-samples "${MAX_INFERENCE_SAMPLES}"
