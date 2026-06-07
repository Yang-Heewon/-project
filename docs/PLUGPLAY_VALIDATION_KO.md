# Plug-and-Play Validation

이 문서는 Indiana 외부 데이터셋과 외부 plugin class를 실제로 꽂아서 검증한 기록이다.

## 검증 대상

```text
dataset: dnamodel/xraydar-multimodal
sample_count: 24
data script: scripts/00_prepare_xraydar_sample.py
pipeline: configs/pipelines/xraydar_plugin_smoke.yaml
```

X-Raydar는 frontal CXR PNG 이미지와 원본 radiology report text를 제공한다. 이 smoke에서는
`report_text`를 canonical `impression` column에 매핑했다. 따라서 이것은 impression-only
benchmark가 아니라 plug-and-play framework 검증이다.

## 실행 명령

```bash
MAX_SAMPLES=24 MAX_INFERENCE_SAMPLES=3 \
bash scripts/run_xraydar_plugin_smoke.sh
```

TextGrad critic plugin 검증:

```bash
python scripts/33_verify_plugin_critic_smoke.py \
  --critic-config configs/models/plugin_style_critic.yaml \
  --out-dir outputs/plugin_critic_smoke
```

## 검증 결과

```text
downloaded rows: 24
split: support=16, inference=8
prediction rows: 6
conditions: no_rag, vision_rag
vision_rag mean_retrieved_k: 3.0
RAG DB encoder: plugin_hash_encoder
generator model_name: plugin_keyword_generator
critic output: optimized_style_profile.txt 생성 성공
```

## 검증된 Plug-In 지점

```text
dataset adapter:
  generic CSV adapter로 X-Raydar CSV를 canonical_samples.csv로 변환

vision encoder:
  vision_encoder_class: examples.plugins.simple_components.PluginHashVisionEncoder
  실제 PNG를 PIL로 열어 image embedding DB 생성

generator:
  generator_class: examples.plugins.simple_components.PluginKeywordGenerator
  paired no_rag / vision_rag prediction 생성

critic:
  critic_class: examples.plugins.simple_components.PluginStyleCritic
  scripts/17_rewrite_prompt_with_qwen_critic.py 경로에서 STYLE_PROFILE rewrite 성공
```

## 주의

`PluginHashVisionEncoder`, `PluginKeywordGenerator`, `PluginStyleCritic`은 smoke test용 작은
컴포넌트다. 이 검증은 framework가 데이터셋/모델 교체를 실제로 수행한다는 것을 확인하는 것이며,
임상 성능을 주장하는 실험이 아니다.
