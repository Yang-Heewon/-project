# Server Setup

GitHub clone 후 재현하기 위한 최소 절차다.

## 1. Clone

```bash
git clone <your-repo-url> vision-rag-cxr
cd vision-rag-cxr
```

## 2. Python Environment

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install -e .
```

GPU 서버에서는 기존 conda 환경을 써도 된다.

```bash
export PYTHONPATH=src
```

## 3. Local Data

기본 config가 기대하는 경로:

```text
data/indiana/images/images_normalized
data/indiana/label/indiana_reports.csv
data/cxrclip/rag_database_cxr-clip.pkl
data/cxrclip/rag_test_query_cxr-clip.pkl
```

Indiana 예제 데이터는 다음 명령으로 받을 수 있다.

```bash
python scripts/00_prepare_indiana_dataset.py --dataset-root data/indiana
```

수동 zip이 있으면:

```bash
python scripts/00_prepare_indiana_dataset.py \
  --dataset-root data/indiana \
  --zip-path /path/to/chest-xrays-indiana-university.zip
```

GitHub에는 raw data, generated outputs, pickle DB, model checkpoint를 올리지 않는다.

## 4. Model Cache

실제 generation에는 다음 모델 접근권한 또는 local cache가 필요하다.

```text
google/medgemma-4b-it
Qwen/Qwen3.5-9B
```

Hugging Face 권한이 필요한 환경:

```bash
huggingface-cli login
```

## 5. CheXbert Labels

최종 실험은 다음 CSV를 입력으로 사용했다.

```text
outputs/production/preprocessed/indiana_paired_samples_chexbert.csv
```

새 서버에서 없으면:

1. `scripts/01_preprocess_indiana.py`로 paired sample 생성
2. `scripts/11_export_chexbert_input.py`로 CheXbert input 생성
3. 외부 CheXbert repo/checkpoint로 label 추론
4. `scripts/10_merge_chexbert_labels.py`로 merge

## 6. Quick Import/Test Check

```bash
bash scripts/run_readme_smoke_pipeline.sh
python -m compileall -q scripts src tests
pytest
```

## 7. Main Runs

Prompt selection:

```bash
RUN_NAME=textgrad_full_inference_5gpu_epochs \
MEDGEMMA_GPU_IDS=1,2,3,4,6 \
CRITIC_GPU_IDS=1,3 \
DEV_SET_SIZE=1022 \
MAX_EPOCHS=3 \
bash scripts/run_textgrad_dev100_prompt_epochs.sh
```

Controlled oracle RAG:

```bash
RUN_NAME=textgrad_full_prompt_mesh_problem_controlled_rag_5gpu \
STYLE_PROFILE_PATH=configs/prompts/textgrad_full_inference_best_style_profile.txt \
PROMPT_VERSION=textgrad_full_inference_mesh_problem_oracle_v1 \
bash scripts/run_mesh_problem_controlled_rag_5gpu_sharded.sh
```

CXR-CLIP retrieval:

```bash
python scripts/28_evaluate_cxrclip_retrieval.py \
  --config configs/experiments/cxrclip_retrieval_eval.yaml
```

CXR-CLIP RAG vs No-RAG:

```bash
python scripts/31_run_cxrclip_textgrad_rag_comparison.py \
  --config configs/experiments/cxrclip_textgrad_rag_vs_no_rag.yaml
```
