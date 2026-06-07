"""MeSH/Problems auxiliary audit mapper.

CheXbert는 free-text report labeler이고, MeSH/Problems는 dataset annotation 성격이 다르다.
따라서 MeSH/Problems를 primary GT로 강제하지 않고,
CheXbert label과 충돌/일치 여부를 보는 보조 audit feature로 저장한다.
"""

from __future__ import annotations

from .labeler_chexbert import CHEXBERT_LABELS, KEYWORDS


def map_mesh_problems_to_labels(mesh: str, problems: str) -> dict[str, int]:
    """MeSH + Problems 문자열을 14-label multi-hot으로 약하게 매핑한다."""
    text = f"{mesh} {problems}".lower()
    out = {label: 0 for label in CHEXBERT_LABELS}

    for label, kws in KEYWORDS.items():
        if any(kw in text for kw in kws):
            out[label] = 1

    if "normal" in text or "no finding" in text:
        out["No Finding"] = 1

    return out
