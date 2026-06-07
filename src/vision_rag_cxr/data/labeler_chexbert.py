"""CheXbert/CheXpert 14-label 정규화 모듈.

Production 권장:
- CheXbert checkpoint를 준비한 뒤 backend='chexbert'로 사용한다.

현재 template의 기본값:
- backend='keyword_fallback'
- 서버에서 CheXbert 설치 전에도 E2E 흐름이 깨지지 않도록 간단한 keyword fallback을 제공한다.
- 논문/발표 결과에는 fallback labeler를 사용하면 안 된다.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import pandas as pd


CHEXBERT_LABELS = [
    "No Finding",
    "Enlarged Cardiomediastinum",
    "Cardiomegaly",
    "Lung Lesion",
    "Lung Opacity",
    "Edema",
    "Consolidation",
    "Pneumonia",
    "Atelectasis",
    "Pneumothorax",
    "Pleural Effusion",
    "Pleural Other",
    "Fracture",
    "Support Devices",
]


# 매우 단순한 fallback keyword map.
# 실제 실험에서는 CheXbert backend를 사용해야 한다.
KEYWORDS = {
    "Cardiomegaly": ["cardiomegaly", "enlarged heart", "cardiac enlargement", "borderline cardiomegaly"],
    "Enlarged Cardiomediastinum": ["enlarged cardiomediastinal", "enlarged cardiomediastinum", "mediastinal widening", "widened mediastinum"],
    "Lung Lesion": ["nodule", "mass", "lesion", "granuloma"],
    "Lung Opacity": ["opacity", "opacities", "infiltrate", "airspace disease"],
    "Edema": ["edema", "pulmonary vascular congestion", "vascular congestion"],
    "Consolidation": ["consolidation", "consolidative"],
    "Pneumonia": ["pneumonia"],
    "Atelectasis": ["atelectasis", "atelectatic"],
    "Pneumothorax": ["pneumothorax"],
    "Pleural Effusion": ["pleural effusion", "effusion"],
    "Pleural Other": ["pleural thickening", "pleural scar", "pleural calcification"],
    "Fracture": ["fracture", "fractures", "rib deformity"],
    "Support Devices": ["tube", "catheter", "picc", "pacemaker", "sternotomy", "line", "device"],
}

NEGATION_CUES = ["no", "without", "negative for", "absent", "free of", "no evidence of", "no focal"]
UNCERTAIN_HINTS = ["possible", "may represent", "cannot exclude", "questionable", "suggest", "likely", "suspect"]


def _sentences(text: str) -> list[str]:
    """fallback negation 판단을 위해 문장을 거칠게 나눈다."""
    return [s.strip() for s in re.split(r"[.;\n]+", text.lower()) if s.strip()]


def _keyword_is_negated(sentence: str, keyword: str) -> bool:
    """keyword가 들어간 같은 문장/구절 안의 negation을 약하게 판정한다.

    예: "No displaced rib fractures, pneumothorax, or pleural effusion identified"처럼
    comma list 전체가 negation scope에 들어가는 IU report 표현을 잡기 위한 fallback이다.
    """
    if keyword not in sentence:
        return False
    kw_pos = sentence.find(keyword)
    before = sentence[:kw_pos]
    local = sentence[max(0, kw_pos - 80): kw_pos + len(keyword) + 40]

    if any(cue in local for cue in ["no evidence of", "negative for", "without", "absent"]):
        return True
    if re.search(r"\bno\b", before[-80:]):
        return True
    if re.search(rf"{re.escape(keyword)}[^,.;]{{0,40}}\bnot\b", sentence):
        return True
    return False


def _keyword_is_uncertain(sentence: str, keyword: str) -> bool:
    if keyword not in sentence:
        return False
    kw_pos = sentence.find(keyword)
    local = sentence[max(0, kw_pos - 50): kw_pos + len(keyword) + 50]
    return any(h in local for h in UNCERTAIN_HINTS)


@dataclass
class CheXbertLikeLabeler:
    """CheXbert backend 또는 fallback keyword backend를 감싸는 labeler."""

    backend: str = "keyword_fallback"
    checkpoint_path: str | None = None
    uncertain_policy: str = "u_one"

    def label_texts(self, texts: list[str]) -> list[dict[str, int]]:
        """여러 report text를 CheXbert 14-label dict로 변환한다."""
        if self.backend == "chexbert":
            return self._label_with_chexbert(texts)
        return [self._keyword_label(t) for t in texts]

    def _label_with_chexbert(self, texts: list[str]) -> list[dict[str, int]]:
        """실제 CheXbert 호출 지점.

        이 template에서는 checkpoint/path/환경 차이가 크기 때문에 명시적으로 NotImplementedError를 낸다.
        서버에서 CheXbert repo를 설치한 뒤 이 함수에 inference wrapper를 연결하면 된다.
        현재 저장소에는 scripts/11_export_chexbert_input.py와 scripts/10_merge_chexbert_labels.py가 있어
        외부 CheXbert 실행 결과를 canonical CSV에 병합하는 경로는 이미 분리되어 있다.
        """
        raise NotImplementedError(
            "CheXbert backend는 서버의 CheXbert checkpoint/환경에 맞춰 연결해야 합니다. "
            "우선 configs/data/indiana.yaml에서 labeler_backend: keyword_fallback으로 pipeline을 검증하고, "
            "production label은 scripts/11_export_chexbert_input.py -> /root/CheXbert/run_chexbert.py -> scripts/10_merge_chexbert_labels.py 흐름으로 병합하세요."
        )

    def _keyword_label(self, text: str) -> dict[str, int]:
        """간단한 keyword 기반 fallback labeler.

        값 의미:
        - 1: positive
        - 0: negative/blank
        - uncertain은 uncertain_policy에 따라 1 또는 0으로 변환된다.
        """
        lower = str(text).lower()
        sents = _sentences(lower)
        labels = {label: 0 for label in CHEXBERT_LABELS}

        any_positive = False
        for label, kws in KEYWORDS.items():
            for kw in kws:
                hit_sentences = [sent for sent in sents if kw in sent]
                if not hit_sentences:
                    continue

                positive_for_kw = False
                for sent in hit_sentences:
                    if _keyword_is_negated(sent, kw):
                        continue
                    if _keyword_is_uncertain(sent, kw):
                        if self.uncertain_policy == "u_one":
                            positive_for_kw = True
                        continue
                    positive_for_kw = True

                if positive_for_kw:
                    labels[label] = 1
                    any_positive = True

        # 명시적으로 no acute disease / normal 등이 있고 양성 label이 없으면 No Finding 처리.
        no_finding_phrases = [
            "no acute cardiopulmonary",
            "no acute disease",
            "normal chest",
            "no active disease",
            "no acute pulmonary findings",
            "no cardiopulmonary abnormality",
        ]
        labels["No Finding"] = 1 if (not any_positive and any(p in lower for p in no_finding_phrases)) else 0
        return labels


def select_label_text(row: pd.Series, primary: str, secondary: str) -> str:
    """config의 label source 정책에 따라 labeler 입력 text를 만든다."""
    impression = str(row.get("impression", "") or "")
    findings = str(row.get("findings", "") or "")

    if primary == "impression" and impression.strip():
        return impression
    if secondary == "findings_plus_impression":
        return (findings + "\n" + impression).strip()
    return impression or findings
