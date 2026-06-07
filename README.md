# Vision-RAG-CXR

Plug-and-play Vision-RAG framework for chest X-ray impression generation.

The original experiments used the Indiana University Chest X-ray collection,
MedGemma, Qwen critic feedback, controlled MeSH/Problems retrieval, and
precomputed CXR-CLIP retrieval. The repository is now organized so that Indiana
is an example dataset, while the pipeline itself can be reused with another CXR
dataset, another VLM generator, another TextGrad critic, or another vision
encoder.

Large local artifacts are intentionally not committed: raw datasets, model
weights, logs, outputs, and CXR-CLIP pickle databases stay under ignored paths
such as `data/`, `outputs/`, `logs/`, and `checkpoints/`.

## What This Pipeline Does

Given a CXR dataset, the framework can:

1. Convert data to a canonical sample table.
2. Create a support/inference split without UID leakage.
3. Build a RAG support database with either metadata-only retrieval, a plug-in
   vision encoder, or precomputed CXR-CLIP embeddings.
4. Generate paired `no_rag` and `vision_rag` impressions with a VLM.
5. Compare conditions with CheXbert-style labels or the built-in keyword
   fallback labeler.
6. Optionally run TextGrad-style prompt rewriting with a critic LLM.

The core idea is simple:

```text
dataset adapter -> canonical_samples.csv -> split -> support DB
                                            -> VLM impression generation
                                            -> paired RAG vs No-RAG evaluation
```

## Install

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install -e .
```

GPU production runs require local Hugging Face access/cache for the models you
configure, for example:

```text
google/medgemma-4b-it
Qwen/Qwen3.5-9B
```

## Quick Start: Indiana Example

The Indiana/Open-i CXR collection is the default example. The official Open-i
FAQ lists the Indiana CXR images/reports and license information. This README
uses the Kaggle mirror because it is easiest to download through a CLI.

First configure Kaggle:

```bash
mkdir -p ~/.kaggle
# place kaggle.json at ~/.kaggle/kaggle.json
chmod 600 ~/.kaggle/kaggle.json
```

Download and stage the dataset into repo-local paths:

```bash
python scripts/00_prepare_indiana_dataset.py \
  --dataset-root data/indiana
```

If you downloaded the archive manually, use:

```bash
python scripts/00_prepare_indiana_dataset.py \
  --dataset-root data/indiana \
  --zip-path /path/to/chest-xrays-indiana-university.zip
```

Expected local layout:

```text
data/indiana/label/indiana_reports.csv
data/indiana/label/indiana_projections.csv       # optional
data/indiana/images/images_normalized/*.png
data/indiana/DATASET_READY.json
```

Run the README smoke pipeline:

```bash
bash scripts/run_readme_smoke_pipeline.sh
```

This uses real Indiana data, builds the split and support DB, then runs a
CPU-safe placeholder generator for 2 inference samples. It verifies the full
wiring but does not produce scientific model results.

Outputs:

```text
outputs/readme_smoke/preprocessed/indiana_paired_samples.csv
outputs/readme_smoke/splits/split_seed_0.csv
outputs/readme_smoke/rag_db/support_metadata.*
outputs/readme_smoke/final_rag_vs_no_rag/predictions.csv
outputs/readme_smoke/comparison/metrics_by_condition.csv
outputs/readme_smoke/pipeline_manifest.json
```

To run the same config directly:

```bash
python scripts/run_plugplay_e2e.py \
  --config configs/pipelines/indiana_smoke.yaml \
  --max-inference-samples 2
```

## Real Plug-In Validation: X-Raydar

To verify that the framework is not hard-coded to Indiana, this repository also
includes a second runnable smoke path using the public
`dnamodel/xraydar-multimodal` dataset. X-Raydar provides frontal CXR PNG images
with original radiology report text and annotations. The dataset is for academic
research and non-commercial evaluation; check the dataset card before reuse.

Run:

```bash
MAX_SAMPLES=24 MAX_INFERENCE_SAMPLES=3 \
bash scripts/run_xraydar_plugin_smoke.sh
```

This command:

1. Downloads `annotations.jsonl` and 24 PNG images from X-Raydar into
   `data/xraydar_sample`.
2. Converts them with the generic CSV adapter.
3. Builds a RAG support DB using an external class-path vision encoder:
   `examples.plugins.simple_components.PluginHashVisionEncoder`.
4. Generates paired `no_rag` and `vision_rag` rows using an external class-path
   generator:
   `examples.plugins.simple_components.PluginKeywordGenerator`.
5. Writes paired comparison metrics.

The validation run in this repo produced:

```text
downloaded rows: 24
split: support=16, inference=8
generated rows: 6
conditions: no_rag, vision_rag
vision_rag retrieved_k: 3
vision_encoder_name: plugin_hash_encoder
generator model_name: plugin_keyword_generator
```

TextGrad critic class-path loading is verified separately:

```bash
python scripts/33_verify_plugin_critic_smoke.py \
  --critic-config configs/models/plugin_style_critic.yaml \
  --out-dir outputs/plugin_critic_smoke
```

This uses:

```text
examples.plugins.simple_components.PluginStyleCritic
```

These plug-in components are deliberately tiny smoke models. They prove that
dataset/model swapping works; they are not clinical VLMs or retrieval models.

## Canonical Dataset Contract

Every dataset adapter must output a CSV with at least:

```text
uid
frontal_path
impression
chexbert_labels_binary
```

Recommended optional columns:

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

`chexbert_labels_binary` is a JSON dict over the 14 CheXbert/CheXpert labels.
If your dataset does not have these labels, the generic adapter can create
keyword-fallback labels for pipeline testing. Use real CheXbert or human labels
for final clinical claims.

## Plug In Your Own Dataset

Copy the generic data config:

```bash
cp configs/data/generic_cxr_template.yaml configs/data/my_dataset.yaml
```

Edit:

```yaml
source_csv: data/my_dataset/reports.csv
image_root: data/my_dataset/images
output_dir: outputs/my_dataset/preprocessed

column_mapping:
  uid: study_id
  frontal_path: image_path
  lateral_path: lateral_image_path
  findings: findings
  impression: impression
```

Prepare the canonical dataset:

```bash
python scripts/00_prepare_generic_cxr_dataset.py \
  --config configs/data/my_dataset.yaml
```

Then copy the pipeline template:

```bash
cp configs/pipelines/generic_e2e_template.yaml configs/pipelines/my_dataset_e2e.yaml
```

Point `dataset.config`, `retrieval.config`, and `experiment.generator_config`
to your chosen components, then run:

```bash
python scripts/run_plugplay_e2e.py \
  --config configs/pipelines/my_dataset_e2e.yaml
```

The template starts with `dummy_hash_smoke` and `medgemma_placeholder` so the
pipeline is runnable. Replace them with a real encoder and generator for actual
retrieval/generation quality.

## Plug In A Vision Encoder

A retrieval encoder implements `BaseVisionEncoder`:

```python
from vision_rag_cxr.models.base import BaseVisionEncoder

class MyCXRVisionEncoder(BaseVisionEncoder):
    def encode_image(self, frontal_path: str, lateral_path: str | None = None):
        ...

    def encode_text(self, text: str):
        ...
```

Then configure:

```yaml
vision_encoder_class: my_project.encoders.MyCXRVisionEncoder
vision_encoder_name: my_cxr_encoder
retrieval_backend: embedding
related_backend: embedding
metadata_only: false
```

Use `configs/retrieval/plugin_vision_encoder_template.yaml` as the starting
point. The builder writes support metadata, embeddings, label vectors, and a
FAISS index under the configured RAG output directory.

## Plug In A Generator VLM

A generator implements `BaseGenerator`:

```python
from vision_rag_cxr.models.base import BaseGenerator

class MyReportGenerator(BaseGenerator):
    def generate_impression(self, sample, prompt, context_examples=None) -> str:
        ...

    def generate_localization(self, sample, prompt, context_examples=None) -> dict:
        ...
```

Then configure:

```yaml
generator_class: my_project.generators.MyReportGenerator
model_name: my_generator
```

The built-in MedGemma adapter is configured in:

```text
configs/models/medgemma_real.yaml
configs/models/medgemma_placeholder.yaml
```

## Plug In A TextGrad Critic

A critic implements `BaseCritic`:

```python
from vision_rag_cxr.models.base import BaseCritic

class MyPromptCritic(BaseCritic):
    def critique(self, prediction, target, sample, metrics) -> str:
        ...

    def rewrite_style_profile(self, current_style_profile, critiques, metric_summary) -> str:
        ...
```

Then configure:

```yaml
critic_class: my_project.critics.MyPromptCritic
model_name: my_critic
```

The built-in Qwen critic config is:

```text
configs/models/qwen35_9b_critic.yaml
```

Prompt rewriting entrypoint:

```bash
python scripts/17_rewrite_prompt_with_qwen_critic.py \
  --critic_config configs/models/qwen35_9b_critic.yaml \
  --predictions_csv outputs/.../predictions.csv \
  --scores_csv outputs/.../scores.csv \
  --out_dir outputs/.../critic_rewrite
```

## Production Indiana Reproduction

The smoke path proves the framework wiring. Production reproduction needs real
labels, model weights, and retrieval artifacts.

1. Preprocess Indiana:

```bash
python scripts/01_preprocess_indiana.py \
  --config configs/data/indiana.yaml \
  --out_dir outputs/production/preprocessed
```

2. Export and merge CheXbert labels:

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

3. Create split:

```bash
python scripts/02_create_stratified_split.py \
  --data_csv outputs/production/preprocessed/indiana_paired_samples_chexbert.csv \
  --config configs/split/stratified_70_30.yaml \
  --out_dir outputs/production/splits
```

4. Controlled MeSH/Problems RAG:

```bash
RUN_NAME=textgrad_full_prompt_mesh_problem_controlled_rag_5gpu \
STYLE_PROFILE_PATH=configs/prompts/textgrad_full_inference_best_style_profile.txt \
PROMPT_VERSION=textgrad_full_inference_mesh_problem_oracle_v1 \
bash scripts/run_mesh_problem_controlled_rag_5gpu_sharded.sh
```

This is an oracle/control path because it uses query MeSH/Problems metadata.
Do not present it as no-leakage retrieval.

5. CXR-CLIP precomputed retrieval:

Place the pickle files here:

```text
data/cxrclip/rag_database_cxr-clip.pkl
data/cxrclip/rag_test_query_cxr-clip.pkl
```

Then run:

```bash
python scripts/28_evaluate_cxrclip_retrieval.py \
  --config configs/experiments/cxrclip_retrieval_eval.yaml

python scripts/31_run_cxrclip_textgrad_rag_comparison.py \
  --config configs/experiments/cxrclip_textgrad_rag_vs_no_rag.yaml
```

If predictions already exist, run comparison only:

```bash
python scripts/30_compare_rag_generation.py \
  --config configs/experiments/cxrclip_textgrad_rag_vs_no_rag.yaml \
  --predictions-path outputs/cxrclip_textgrad_rag_vs_no_rag/final_rag_vs_no_rag/predictions.csv
```

## Repository Layout

```text
configs/data/                 dataset adapters and templates
configs/models/               generator and critic configs
configs/pipelines/            E2E pipeline configs
configs/retrieval/            metadata, embedding, CXR-CLIP retrieval configs
examples/plugins/             external class-path plug-in examples
docs/                         Korean guides and retained result summaries
docs/results/                 small final result tables/figures/HTML
scripts/00_*                  dataset preparation
scripts/run_plugplay_e2e.py   config-driven E2E orchestrator
scripts/run_xraydar_plugin_smoke.sh
                               external dataset + plug-in validation wrapper
scripts/01-32                 retained experiment utilities
src/vision_rag_cxr/           package code and plug-in interfaces
tests/                        lightweight unit tests
```

## Caveats

- Indiana CXR does not provide official bounding-box ground truth. Localization
  outputs are audit/proxy artifacts, not mAP/IoU evidence.
- Metadata-only MeSH/Problems retrieval is an oracle upper-bound.
- CXR-CLIP pickle files are not included in GitHub because they are generated
  data artifacts.
- Placeholder generator and dummy hash encoder exist only to verify wiring.
- Use real clinical labels and human review before making clinical claims.

## Tests

```bash
pytest
python -m compileall -q scripts src tests
```
