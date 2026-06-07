# Retained Result Summary

이 문서는 GitHub 정리 후 남긴 주요 실험 결과만 요약한다. 수치는 현재 repo 정리 전 산출물에서 가져온 것이다.

## 데이터

```text
raw Indiana report rows: 3851
paired frontal/lateral UID: 3405
support UID: 2383
inference UID: 1022
CXR-CLIP support image rows: 4111
CXR-CLIP query image rows: 1031
CXR-CLIP retained generation comparison: 500 UID x 2 conditions
```

## TextGrad-Style Prompt Selection

전체 inference UID 1022개에서 3개 epoch 후보를 평가했다.

최종 선택:

```text
best_epoch: epoch_01_candidate
candidate_mean: 0.5807
baseline_mean: 0.5776
delta: +0.0031
candidate_micro_f1: 0.5061
baseline_micro_f1: 0.4877
lesion_preservation_pass: true
```

해석:

- 큰 성능 향상 주장보다는 병변 보존 gate를 통과한 prompt style 선택 결과로 보는 것이 정확하다.
- 최종 prompt는 `configs/prompts/textgrad_full_inference_best_style_profile.txt`에 보존했다.

## Controlled MeSH/Problems RAG

이 실험은 query MeSH/Problems를 사용하는 oracle upper-bound이다. final no-leakage claim으로 쓰면 안 된다.

Final paired comparison:

| Metric | No-RAG | Vision-RAG | Delta |
|---|---:|---:|---:|
| micro F1 | 0.1276 | 0.5822 | +0.4546 |
| macro F1 | 0.1143 | 0.4067 | +0.2924 |
| labelwise accuracy | 0.8834 | 0.9421 | +0.0587 |
| hamming loss | 0.1166 | 0.0579 | -0.0587 |
| mean abnormal F1 | 0.4760 | 0.7559 | +0.2799 |

Paired summary:

```text
n_pairs: 1022
improved: 383
same: 561
worse: 78
mean_delta_abnormal_f1: +0.2799
```

## CXR-CLIP Retrieval

Precomputed CXR-CLIP embedding retrieval evaluation:

| k | exact label-set hit rate | abnormal label recall | mean label Jaccard |
|---:|---:|---:|---:|
| 1 | 0.2047 | 0.1863 | 0.2584 |
| 3 | 0.4394 | 0.3706 | 0.2614 |
| 5 | 0.5306 | 0.4977 | 0.2513 |
| 10 | 0.6596 | 0.6883 | 0.2526 |

해석:

- top-k가 커질수록 query abnormal label을 포함하는 support example을 찾을 확률이 증가했다.
- top-5는 downstream RAG generation에서 사용한 기본 설정이다.

## CXR-CLIP RAG vs No-RAG

500 UID paired generation comparison:

| Metric | No-RAG | CXR-CLIP RAG | Delta |
|---|---:|---:|---:|
| micro F1 | 0.1424 | 0.3318 | +0.1894 |
| macro F1 | 0.0877 | 0.1474 | +0.0597 |
| subset accuracy | 0.1400 | 0.2380 | +0.0980 |
| labelwise accuracy | 0.8847 | 0.8970 | +0.0123 |
| hamming loss | 0.1153 | 0.1030 | -0.0123 |
| mean abnormal F1 | 0.3867 | 0.4540 | +0.0673 |

Paired summary:

```text
n_pairs: 500
improved: 105
same: 320
worse: 75
mean_delta_abnormal_f1: +0.0673
```

해석:

- CXR-CLIP RAG는 No-RAG보다 micro-level label agreement를 개선했다.
- 다수 case가 unchanged인 이유는 normal/sparse label case가 많고, 평가 labeler가 keyword fallback이었기 때문이다.
- 최종 임상 claim 전에는 CheXbert 또는 human review 기반 재평가가 필요하다.

## Localization / BBox Proxy

IU에는 official bbox GT가 없다.

따라서 다음 값은 strict IoU/mAP가 아니라 VLM output의 proxy score와 text-grounding sanity check다.

VLM image-only localization baseline:

```text
n: 1022
mean_abnormal_f1: 0.7323
mean_bbox_validity: 0.9936
mean_anatomy_proxy: 0.0682
micro_f1: 0.6392
```

Controlled RAG bbox/text grounding summary:

| Experiment | Mean grounding score | Mean pathology match | Mean location match |
|---|---:|---:|---:|
| image_only_localization | 0.0625 | 0.0930 | 0.0625 |
| unrelated_rag_localization | 0.0373 | 0.0519 | 0.0373 |
| related_rag_localization | 0.2190 | 0.2720 | 0.2190 |

## Retained Lightweight Artifacts

```text
docs/results/performance_metrics.csv
docs/results/per_sample_scores.csv
docs/results/analysis_summary.json
docs/results/report.html
docs/results/bbox_text_grounding_summary.csv
docs/results/bbox_text_grounding_report.html
docs/results/case_overlays/
```

These are small enough for GitHub and useful for review. Full `outputs/` and `logs/` are intentionally excluded.
