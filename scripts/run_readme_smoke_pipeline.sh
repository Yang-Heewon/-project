#!/usr/bin/env bash
set -euo pipefail

DATASET_ROOT="${DATASET_ROOT:-data/indiana}"
MAX_INFERENCE_SAMPLES="${MAX_INFERENCE_SAMPLES:-2}"

if [[ "${DOWNLOAD_DATA:-0}" == "1" ]]; then
  python scripts/00_prepare_indiana_dataset.py --dataset-root "${DATASET_ROOT}"
fi

if [[ ! -f "${DATASET_ROOT}/label/indiana_reports.csv" ]]; then
  echo "Missing ${DATASET_ROOT}/label/indiana_reports.csv"
  echo "Run one of:"
  echo "  DOWNLOAD_DATA=1 bash scripts/run_readme_smoke_pipeline.sh"
  echo "  python scripts/00_prepare_indiana_dataset.py --zip-path /path/to/indiana.zip"
  exit 1
fi

python scripts/run_plugplay_e2e.py \
  --config configs/pipelines/indiana_smoke.yaml \
  --max-inference-samples "${MAX_INFERENCE_SAMPLES}"
