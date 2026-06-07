"""RAG k-shot context를 prompt에 넣기 위한 formatter."""

from __future__ import annotations

import json
from typing import Any


def _short(value: Any, limit: int = 700) -> str:
    text = "" if value is None else str(value)
    text = " ".join(text.split())
    return text[:limit]


def _labels_summary(value: Any) -> str:
    if not value:
        return ""
    try:
        labels = json.loads(value) if isinstance(value, str) else value
        if isinstance(labels, dict):
            pos = [k for k, v in labels.items() if int(v) == 1]
            return ", ".join(pos) if pos else "No positive 14-label finding"
    except Exception:
        pass
    return _short(value, 500)


def build_context_examples_text(examples: list[dict]) -> str:
    """support examples를 VLM prompt에 넣을 문자열로 변환한다.

    실제 support image tensor는 generator adapter가 ``context_examples`` 원본 list에서 읽는다.
    이 텍스트 formatter는 모든 VLM에서 공통으로 사용할 report-side context를 만든다.
    Retrieval 실험의 공정성을 위해 여기서는 항상 같은 필드/순서로 example을 넣는다.
    """
    if not examples:
        return "[No retrieved support examples provided: run as image-only VLM inference]"

    chunks = []
    for i, ex in enumerate(examples, start=1):
        retrieval_mode = ex.get("retrieval_mode", "unknown")
        chunks.append(
            f"[Retrieved Example {i}]\n"
            f"Retrieval mode: {retrieval_mode}\n"
            f"Rank: {ex.get('rank', i)}\n"
            f"UID: {ex.get('uid')}\n"
            f"Frontal image path: {ex.get('frontal_path', '')}\n"
            f"Lateral image path: {ex.get('lateral_path', '')}\n"
            f"Positive 14-label findings: {_labels_summary(ex.get('chexbert_labels_binary', ''))}\n"
            f"MeSH: {_short(ex.get('mesh', ex.get('MeSH', '')), 500)}\n"
            f"Problems: {_short(ex.get('problems', ex.get('Problems', '')), 500)}\n"
            f"Findings: {_short(ex.get('findings', ''), 900)}\n"
            f"Impression: {_short(ex.get('impression', ''), 700)}\n"
            f"Retrieval score: {ex.get('retrieval_score', '')}\n"
            f"Instruction reminder: this example is reference context only; do not copy its diagnosis unless visible in the target image.\n"
        )
    return "\n".join(chunks)
