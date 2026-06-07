# Curated Pipeline Guide

이 문서는 GitHub 정리 후 남긴 실제 사용 파이프라인만 설명한다.

## 남긴 파이프라인

1. Indiana CXR 전처리
2. CheXbert label merge
3. 7:3 multilabel stratified split
4. TextGrad-style prompt selection
5. MeSH/Problems controlled RAG ablation
6. CXR-CLIP retrieval evaluation
7. CXR-CLIP RAG vs No-RAG generation
8. 결과 시각화와 casebook 생성

삭제한 항목은 old E2E smoke, dummy-hash full pipeline, placeholder prompt optimization, 오래된 experiment yaml이다.

## 1. 데이터 준비

기본 경로:

```text
/root/data/images/images_normalized
/root/data/label/indiana_reports.csv
/root/cxr-clip/rag_database_cxr-clip.pkl
/root/cxr-clip/rag_test_query_cxr-clip.pkl
```

전처리:

```bash
python scripts/01_preprocess_indiana.py \
  --config configs/data/indiana.yaml \
  --out_dir outputs/production/preprocessed
```

CheXbert 입력 export:

```bash
python scripts/11_export_chexbert_input.py \
  --paired_csv outputs/production/preprocessed/indiana_paired_samples.csv \
  --out_csv outputs/production/preprocessed/chexbert_input_reports.csv \
  --source impression
```

외부 CheXbert 실행 후 output을 merge:

```bash
python scripts/10_merge_chexbert_labels.py \
  --paired_csv outputs/production/preprocessed/indiana_paired_samples.csv \
  --chexbert_csv outputs/production/preprocessed/chexbert_output_labels.csv \
  --out_csv outputs/production/preprocessed/indiana_paired_samples_chexbert.csv \
  --uncertain_policy u_one
```

## 2. Split

```bash
python scripts/02_create_stratified_split.py \
  --data_csv outputs/production/preprocessed/indiana_paired_samples_chexbert.csv \
  --config configs/split/stratified_70_30.yaml \
  --out_dir outputs/production/splits
```

유지된 최종 실험 기준:

```text
paired UID: 3405
support: 2383
inference: 1022
```

## 3. TextGrad-Style Prompt Selection

MedGemma weight는 고정하고 Qwen critic이 `STYLE_PROFILE`만 rewrite한다.

```bash
RUN_NAME=textgrad_full_inference_5gpu_epochs \
MEDGEMMA_GPU_IDS=1,2,3,4,6 \
CRITIC_GPU_IDS=1,3 \
DEV_SET_SIZE=1022 \
MAX_EPOCHS=3 \
bash scripts/run_textgrad_dev100_prompt_epochs.sh
```

핵심 산출물:

```text
outputs/textgrad_full_inference_5gpu_epochs/epoch_summary/textgrad_epoch_summary.csv
outputs/textgrad_full_inference_5gpu_epochs/epoch_summary/best_style_profile.txt
```

최종 선택 prompt는 GitHub에 다음 파일로 보존했다.

```text
configs/prompts/textgrad_full_inference_best_style_profile.txt
```

## 4. Controlled RAG Ablation

MeSH/Problems controlled retrieval은 GT metadata를 쓰는 oracle upper-bound이다.
논문/보고서에서는 final no-leakage retrieval 성능이 아니라 control experiment로 설명해야 한다.

```bash
RUN_NAME=textgrad_full_prompt_mesh_problem_controlled_rag_5gpu \
STYLE_PROFILE_PATH=configs/prompts/textgrad_full_inference_best_style_profile.txt \
PROMPT_VERSION=textgrad_full_inference_mesh_problem_oracle_v1 \
bash scripts/run_mesh_problem_controlled_rag_5gpu_sharded.sh
```

관련 결과 요약과 HTML 생성:

```bash
python scripts/24_make_performance_visualization.py
python scripts/25_make_bbox_text_grounding_visualization.py
python scripts/26_make_bbox_case_visualizations.py
python scripts/27_make_rag_success_casebook.py
```

## 5. CXR-CLIP Retrieval Evaluation

```bash
python scripts/28_evaluate_cxrclip_retrieval.py \
  --config configs/experiments/cxrclip_retrieval_eval.yaml
```

핵심 산출물:

```text
outputs/cxrclip_retrieval_eval/aggregate_metrics.csv
outputs/cxrclip_retrieval_eval/per_query_metrics.csv
outputs/cxrclip_retrieval_eval/retrieved_neighbors.csv
```

## 6. CXR-CLIP RAG vs No-RAG

```bash
python scripts/31_run_cxrclip_textgrad_rag_comparison.py \
  --config configs/experiments/cxrclip_textgrad_rag_vs_no_rag.yaml
```

이미 prediction이 있으면 비교만 다시 수행한다.

```bash
python scripts/30_compare_rag_generation.py \
  --config configs/experiments/cxrclip_textgrad_rag_vs_no_rag.yaml \
  --predictions-path outputs/cxrclip_textgrad_rag_vs_no_rag/final_rag_vs_no_rag/predictions.csv
```

HTML report:

```bash
python scripts/32_make_cxrclip_rag_html_report.py
```

## 7. Localization Baseline

IU에는 official bbox GT가 없다. 이 파이프라인은 bbox IoU 평가가 아니라 VLM localization proxy와 human audit 후보 생성에 가깝다.

```bash
RUN_NAME=vlm_bbox_baseline_5gpu \
GPU_IDS=1,2,3,4,6 \
bash scripts/run_vlm_localization_baseline_5gpu_sharded.sh
```

## 8. GitHub에 올리지 않는 것

`.gitignore`에서 다음을 제외한다.

```text
outputs/
logs/
data/
checkpoints/
*.pkl
*.pth
*.safetensors
```

최종 결과의 작은 표/그림/HTML만 `docs/results/`에 보존했다.
