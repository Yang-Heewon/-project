# Plug-and-Play Pipeline Guide

이 문서는 Indiana CXR을 예제로 쓰되, 다른 CXR 데이터셋/모델/인코더로 갈아끼울 수 있는
현재 구조를 설명한다.

## 핵심 계약

전체 파이프라인은 하나의 canonical CSV를 중심으로 돈다.

```text
dataset adapter -> canonical_samples.csv -> split -> RAG DB -> VLM generation -> comparison
```

최소 필수 column:

```text
uid
frontal_path
impression
chexbert_labels_binary
```

선택 column:

```text
lateral_path
findings
mesh
problems
MeSH
Problems
anatomy_pathology_phrase
indication
comparison
```

`chexbert_labels_binary`는 CheXbert/CheXpert 14-label JSON dict다. 실제 임상 주장을 하려면
CheXbert나 human label을 쓰고, `keyword_fallback`은 배선 확인용으로만 사용한다.

## 1. Indiana 데이터 다운로드와 정리

Kaggle 인증 파일을 준비한다.

```bash
mkdir -p ~/.kaggle
chmod 600 ~/.kaggle/kaggle.json
```

다운로드/정리:

```bash
python scripts/00_prepare_indiana_dataset.py \
  --dataset-root data/indiana
```

수동으로 받은 zip이 있으면:

```bash
python scripts/00_prepare_indiana_dataset.py \
  --dataset-root data/indiana \
  --zip-path /path/to/chest-xrays-indiana-university.zip
```

생성되는 기본 경로:

```text
data/indiana/label/indiana_reports.csv
data/indiana/label/indiana_projections.csv
data/indiana/images/images_normalized/*.png
data/indiana/DATASET_READY.json
```

## 2. README Smoke E2E

```bash
bash scripts/run_readme_smoke_pipeline.sh
```

이 실행은 실제 Indiana 데이터를 읽고 split/RAG DB/generation/comparison을 끝까지 수행한다.
단, `configs/models/medgemma_placeholder.yaml`을 사용하므로 scientific result가 아니라 wiring check다.

주요 산출물:

```text
outputs/readme_smoke/preprocessed/indiana_paired_samples.csv
outputs/readme_smoke/splits/split_seed_0.csv
outputs/readme_smoke/rag_db/support_metadata.*
outputs/readme_smoke/final_rag_vs_no_rag/predictions.csv
outputs/readme_smoke/comparison/metrics_by_condition.csv
outputs/readme_smoke/pipeline_manifest.json
```

직접 orchestrator를 호출하려면:

```bash
python scripts/run_plugplay_e2e.py \
  --config configs/pipelines/indiana_smoke.yaml \
  --max-inference-samples 2
```

## 3. X-Raydar 실제 Plug-In 검증

Indiana에 고정된 코드가 아닌지 확인하기 위해 공개 Hugging Face 데이터셋
`dnamodel/xraydar-multimodal`로도 smoke를 돌렸다. X-Raydar는 frontal CXR PNG,
원본 radiology report text, label/bbox annotation을 포함한다. 라이선스는 academic research
and non-commercial evaluation이므로 재사용 전 dataset card를 확인한다.

```bash
MAX_SAMPLES=24 MAX_INFERENCE_SAMPLES=3 \
bash scripts/run_xraydar_plugin_smoke.sh
```

이 실행은 다음을 검증한다.

```text
data adapter: configs/data/xraydar_sample.yaml
vision encoder plugin: examples.plugins.simple_components.PluginHashVisionEncoder
generator plugin: examples.plugins.simple_components.PluginKeywordGenerator
pipeline config: configs/pipelines/xraydar_plugin_smoke.yaml
```

현재 repo에서 확인한 결과:

```text
downloaded rows: 24
split: support=16, inference=8
generated rows: 6
conditions: no_rag, vision_rag
vision_rag retrieved_k: 3
vision_encoder_name: plugin_hash_encoder
generator model_name: plugin_keyword_generator
```

TextGrad critic plugin 검증:

```bash
python scripts/33_verify_plugin_critic_smoke.py \
  --critic-config configs/models/plugin_style_critic.yaml \
  --out-dir outputs/plugin_critic_smoke
```

사용된 critic:

```text
examples.plugins.simple_components.PluginStyleCritic
```

## 4. 다른 데이터셋 붙이기

template 복사:

```bash
cp configs/data/generic_cxr_template.yaml configs/data/my_dataset.yaml
```

예시 설정:

```yaml
source_csv: data/my_dataset/reports.csv
image_root: data/my_dataset/images
output_dir: outputs/my_dataset/preprocessed

column_mapping:
  uid: study_id
  frontal_path: image_path
  lateral_path: lateral_path
  findings: findings
  impression: impression
```

canonical CSV 생성:

```bash
python scripts/00_prepare_generic_cxr_dataset.py \
  --config configs/data/my_dataset.yaml
```

pipeline template 복사:

```bash
cp configs/pipelines/generic_e2e_template.yaml configs/pipelines/my_dataset_e2e.yaml
python scripts/run_plugplay_e2e.py --config configs/pipelines/my_dataset_e2e.yaml
```

template은 바로 실행되도록 `dummy_hash_smoke`와 `medgemma_placeholder`로 시작한다.
실제 성능 실험에서는 retrieval/generator config를 실제 모델로 교체한다.

## 5. Vision Encoder 교체

`BaseVisionEncoder`를 구현하고 config에 class path를 적는다.

```python
from vision_rag_cxr.models.base import BaseVisionEncoder

class MyCXREncoder(BaseVisionEncoder):
    def encode_image(self, frontal_path, lateral_path=None):
        ...

    def encode_text(self, text):
        ...
```

```yaml
vision_encoder_class: my_project.encoders.MyCXREncoder
retrieval_backend: embedding
related_backend: embedding
metadata_only: false
```

시작점:

```text
configs/retrieval/plugin_vision_encoder_template.yaml
```

## 6. Generator VLM 교체

`BaseGenerator`를 구현하고 config에 class path를 적는다.

```yaml
generator_class: my_project.generators.MyReportGenerator
model_name: my_generator
```

기본 제공:

```text
configs/models/medgemma_real.yaml
configs/models/medgemma_placeholder.yaml
```

## 7. TextGrad Critic 교체

`BaseCritic`을 구현하고 config에 class path를 적는다.

```yaml
critic_class: my_project.critics.MyPromptCritic
model_name: my_critic
```

기본 제공:

```text
configs/models/qwen35_9b_critic.yaml
```

## 8. Production Indiana 경로

전처리:

```bash
python scripts/01_preprocess_indiana.py \
  --config configs/data/indiana.yaml \
  --out_dir outputs/production/preprocessed
```

CheXbert merge:

```bash
python scripts/11_export_chexbert_input.py \
  --paired_csv outputs/production/preprocessed/indiana_paired_samples.csv \
  --out_csv outputs/production/preprocessed/chexbert_input_reports.csv \
  --source impression

python scripts/10_merge_chexbert_labels.py \
  --paired_csv outputs/production/preprocessed/indiana_paired_samples.csv \
  --chexbert_csv outputs/production/preprocessed/chexbert_output_labels.csv \
  --out_csv outputs/production/preprocessed/indiana_paired_samples_chexbert.csv \
  --uncertain_policy u_one
```

split:

```bash
python scripts/02_create_stratified_split.py \
  --data_csv outputs/production/preprocessed/indiana_paired_samples_chexbert.csv \
  --config configs/split/stratified_70_30.yaml \
  --out_dir outputs/production/splits
```

controlled RAG:

```bash
RUN_NAME=textgrad_full_prompt_mesh_problem_controlled_rag_5gpu \
STYLE_PROFILE_PATH=configs/prompts/textgrad_full_inference_best_style_profile.txt \
PROMPT_VERSION=textgrad_full_inference_mesh_problem_oracle_v1 \
bash scripts/run_mesh_problem_controlled_rag_5gpu_sharded.sh
```

CXR-CLIP pickle은 GitHub에 올리지 않고 다음 위치에 둔다.

```text
data/cxrclip/rag_database_cxr-clip.pkl
data/cxrclip/rag_test_query_cxr-clip.pkl
```

실행:

```bash
python scripts/28_evaluate_cxrclip_retrieval.py \
  --config configs/experiments/cxrclip_retrieval_eval.yaml

python scripts/31_run_cxrclip_textgrad_rag_comparison.py \
  --config configs/experiments/cxrclip_textgrad_rag_vs_no_rag.yaml
```

## 9. 주의점

- Indiana에는 official bbox GT가 없으므로 localization 결과는 human audit 후보로 해석한다.
- MeSH/Problems retrieval은 query metadata를 쓰는 oracle upper-bound다.
- placeholder generator와 dummy hash encoder는 wiring check 전용이다.
- 최종 주장은 CheXbert/human label, 실제 VLM, 실제 vision encoder로 다시 검증해야 한다.
