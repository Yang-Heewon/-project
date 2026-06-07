# Vision-RAG-CXR

Curated research code for Indiana University chest X-ray report generation experiments with MedGemma, lesion-preserving prompt selection, controlled RAG, and CXR-CLIP precomputed retrieval.

This repository has been cleaned for GitHub. It keeps only the workflows that were actually useful in the final experiments:

1. Indiana CXR preprocessing and CheXbert-style label preparation
2. Stratified support/inference splitting
3. MedGemma prompt-preservation checks with TextGrad-style Qwen critic rewrites
4. MeSH/Problems controlled RAG ablation as an oracle upper-bound
5. CXR-CLIP precomputed retrieval evaluation
6. CXR-CLIP RAG vs No-RAG paired generation comparison
7. Lightweight result visualizations and case reports

Generated outputs, logs, model weights, local datasets, and CXR-CLIP pickle databases are intentionally not committed.

## Repository Layout

```text
configs/
  data/                 Indiana dataset paths and labeling policy
  experiments/          CXR-CLIP retrieval and RAG-vs-No-RAG configs
  models/               MedGemma generator and Qwen critic configs
  prompts/              Frozen baseline and selected TextGrad style profiles
  retrieval/            CXR-CLIP precomputed and MeSH/Problems oracle retrievers
  split/                70/30 multilabel split config
docs/
  PIPELINE_GUIDE_KO.md  Korean end-to-end run guide
  RESULT_SUMMARY_KO.md  Korean summary of final retained results
  results/              Small result tables, figures, and HTML case reports
scripts/
  01-03                 preprocessing, split, support DB build
  04, 07                baseline/final generation runners
  10-18                CheXbert merge and prompt-preservation utilities
  19-27                sharded controlled-RAG and visualization utilities
  28-32                CXR-CLIP retrieval/RAG evaluation utilities
src/vision_rag_cxr/     package code
tests/                  lightweight unit tests
```

## Data Expected Locally

Default paths are configured for the original experiment server:

```text
/root/data/images/images_normalized
/root/data/label/indiana_reports.csv
/root/cxr-clip/rag_database_cxr-clip.pkl
/root/cxr-clip/rag_test_query_cxr-clip.pkl
```

The Indiana report CSV is expected to include:

```text
uid, MeSH, Problems, image, indication, comparison, findings, impression
```

For production labels, prepare or copy:

```text
outputs/production/preprocessed/indiana_paired_samples_chexbert.csv
```

If it is missing, export CheXbert input and merge CheXbert output:

```bash
python scripts/01_preprocess_indiana.py \
  --config configs/data/indiana.yaml \
  --out_dir outputs/production/preprocessed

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

## Install

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install -e .
```

GPU model runs require local Hugging Face cache/access for:

```text
google/medgemma-4b-it
Qwen/Qwen3.5-9B
```

## Main Workflows

### 1. Production Split

```bash
python scripts/02_create_stratified_split.py \
  --data_csv outputs/production/preprocessed/indiana_paired_samples_chexbert.csv \
  --config configs/split/stratified_70_30.yaml \
  --out_dir outputs/production/splits
```

Expected split size from the retained experiment:

```text
support: 2383
inference: 1022
```

### 2. Prompt-Preservation / TextGrad-Style Prompt Selection

```bash
RUN_NAME=textgrad_full_inference_5gpu_epochs \
MEDGEMMA_GPU_IDS=1,2,3,4,6 \
CRITIC_GPU_IDS=1,3 \
DEV_SET_SIZE=1022 \
MAX_EPOCHS=3 \
bash scripts/run_textgrad_dev100_prompt_epochs.sh
```

This keeps MedGemma weights fixed and updates only `STYLE_PROFILE` text through Qwen critic feedback. A candidate prompt is accepted only if it passes the lesion-preservation non-inferiority gate.

### 3. Controlled MeSH/Problems RAG Upper-Bound

```bash
RUN_NAME=textgrad_full_prompt_mesh_problem_controlled_rag_5gpu \
STYLE_PROFILE_PATH=configs/prompts/textgrad_full_inference_best_style_profile.txt \
PROMPT_VERSION=textgrad_full_inference_mesh_problem_oracle_v1 \
bash scripts/run_mesh_problem_controlled_rag_5gpu_sharded.sh
```

This is an oracle/control experiment because related retrieval uses query MeSH/Problems metadata. It is useful for testing whether truly related examples help, but it is not a no-leakage final retrieval claim.

### 4. CXR-CLIP Retrieval Evaluation

```bash
python scripts/28_evaluate_cxrclip_retrieval.py \
  --config configs/experiments/cxrclip_retrieval_eval.yaml
```

### 5. CXR-CLIP RAG vs No-RAG Generation

```bash
python scripts/31_run_cxrclip_textgrad_rag_comparison.py \
  --config configs/experiments/cxrclip_textgrad_rag_vs_no_rag.yaml
```

If generation already exists, compare only:

```bash
python scripts/30_compare_rag_generation.py \
  --config configs/experiments/cxrclip_textgrad_rag_vs_no_rag.yaml \
  --predictions-path outputs/cxrclip_textgrad_rag_vs_no_rag/final_rag_vs_no_rag/predictions.csv
```

## Retained Results

Small final artifacts are kept under `docs/results/`.

Important files:

```text
docs/results/performance_metrics.csv
docs/results/analysis_summary.json
docs/results/report.html
docs/results/bbox_text_grounding_summary.csv
docs/results/bbox_text_grounding_report.html
docs/results/case_overlays/
```

See `docs/RESULT_SUMMARY_KO.md` for interpretation and caveats.

## Caveats

- Indiana CXR does not provide official bounding-box ground truth. BBox outputs should be treated as VLM localization proxies or human-audit candidates, not mAP/IoU evidence.
- The MeSH/Problems retriever is an oracle upper-bound and uses query metadata.
- CXR-CLIP precomputed retrieval is the retained no-leakage-style retrieval path.
- The lightweight keyword fallback labeler is useful for internal paired comparison, but final clinical claims should be checked against CheXbert or human review.

## Tests

```bash
pytest
python -m compileall -q scripts src tests
```
