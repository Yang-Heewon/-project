# TextGrad-Style Lesion Preservation

이 repo에서 TextGrad는 model weight update가 아니다.

목표:

```text
MedGemma weights: fixed
optimized variable: STYLE_PROFILE text only
critic: Qwen
acceptance: lesion-preservation non-inferiority gate
```

## 왜 gate가 필요한가

보고서 문장을 더 깔끔하게 만드는 prompt가 병변 언급을 줄이거나 abnormal finding을 normal처럼 만들 수 있다.
따라서 candidate prompt는 impression quality만 보면 안 되고, 같은 UID에서 lesion score가 baseline보다 유의하게 나빠지지 않는지 검사해야 한다.

## 기본 검정

권장 설정:

```text
mode: noninferiority
margin: 0.03
alpha: 0.05
```

의미:

```text
H0: candidate - baseline <= -0.03
H1: candidate - baseline > -0.03
```

candidate가 baseline보다 평균 3 percentage point 이상 나빠졌다고 보기 어렵고 one-sided paired test를 통과하면 prompt를 보존 가능하다고 본다.

## 실행

```bash
RUN_NAME=textgrad_full_inference_5gpu_epochs \
MEDGEMMA_GPU_IDS=1,2,3,4,6 \
CRITIC_GPU_IDS=1,3 \
DEV_SET_SIZE=1022 \
MAX_EPOCHS=3 \
bash scripts/run_textgrad_dev100_prompt_epochs.sh
```

중요 산출물:

```text
outputs/textgrad_full_inference_5gpu_epochs/epoch_summary/textgrad_epoch_summary.csv
outputs/textgrad_full_inference_5gpu_epochs/epoch_summary/best_epoch_report.json
outputs/textgrad_full_inference_5gpu_epochs/epoch_summary/best_style_profile.txt
```

최종 style profile:

```text
configs/prompts/textgrad_full_inference_best_style_profile.txt
```

## 코드 위치

```text
scripts/12_sample_prompt_preservation_ttest.py
scripts/13_merge_prompt_preservation_shards.py
scripts/16_create_textgrad_dev_set.py
scripts/17_rewrite_prompt_with_qwen_critic.py
scripts/18_select_best_textgrad_epoch.py
scripts/run_textgrad_dev100_prompt_epochs.sh
src/vision_rag_cxr/prompting/textgrad_optimizer.py
src/vision_rag_cxr/models/qwen_critic.py
```

## 최종 해석

이 프로젝트의 최종 TextGrad 결과는 "prompt가 크게 성능을 올렸다"보다 "병변 보존 gate를 통과한 prompt style을 선택했다"가 더 정확하다.
