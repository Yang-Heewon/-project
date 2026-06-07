"""MeSH/Problems based controlled retriever.

이 retriever는 Vision-RAG encoder 성능을 평가하기 전, "정말 관련 병변/위치 예시를 넣으면
VLM이 좋아지는가"를 보기 위한 oracle-style controlled retrieval이다.
Query의 GT MeSH/Problems를 쓰므로 final no-leakage retrieval 성능으로 주장하면 안 된다.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from vision_rag_cxr.data.labeler_chexbert import CHEXBERT_LABELS
from vision_rag_cxr.rag.related_retriever import _label_jaccard_scores, _read_metadata

_TOKEN_RE = re.compile(r"[A-Za-z0-9]+")


def _text(value: Any) -> str:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return ""
    return str(value)


def _tokens(value: Any) -> set[str]:
    text = _text(value).lower().replace("/", " ").replace(";", " ").replace("|", " ")
    return {tok for tok in _TOKEN_RE.findall(text) if len(tok) > 1}


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    return float(len(a & b) / max(len(a | b), 1))


def _label_dict(value: Any) -> dict[str, int]:
    if isinstance(value, dict):
        return {label: int(value.get(label, 0)) for label in CHEXBERT_LABELS}
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return {label: 0 for label in CHEXBERT_LABELS}
    try:
        parsed = json.loads(str(value))
    except Exception:
        parsed = {}
    return {label: int(parsed.get(label, 0)) for label in CHEXBERT_LABELS}


def _label_matrix(metadata: pd.DataFrame) -> np.ndarray:
    return np.asarray(
        [[_label_dict(x).get(label, 0) for label in CHEXBERT_LABELS] for x in metadata["chexbert_labels_binary"]],
        dtype="float32",
    )


class MeshProblemRetriever:
    """MeSH/Problems overlap으로 support examples를 가져오는 controlled retriever."""

    def __init__(self, metadata: pd.DataFrame, config: dict, label_vectors: np.ndarray | None = None):
        self.metadata = metadata.reset_index(drop=True)
        self.config = config
        self.label_vectors = label_vectors if label_vectors is not None else _label_matrix(self.metadata)
        self.support_mesh_tokens = [
            _tokens(row.get("mesh", row.get("MeSH", ""))) for _, row in self.metadata.iterrows()
        ]
        self.support_problem_tokens = [
            _tokens(row.get("problems", row.get("Problems", ""))) for _, row in self.metadata.iterrows()
        ]
        self.support_phrase_tokens = [
            _tokens(row.get("anatomy_pathology_phrase", "")) for _, row in self.metadata.iterrows()
        ]

    @classmethod
    def from_config(cls, config: dict) -> "MeshProblemRetriever":
        output_dir = Path(config.get("output_dir", "outputs/rag"))
        metadata_path = config.get("support_metadata_path", output_dir / "support_metadata.parquet")
        metadata = _read_metadata(metadata_path)
        label_path = Path(config.get("label_vectors_path", output_dir / "label_vectors.npy"))
        label_vectors = np.load(label_path) if label_path.exists() else None
        return cls(metadata, config, label_vectors=label_vectors)

    def _query_tokens(self, query_sample: dict) -> tuple[set[str], set[str], set[str]]:
        mesh_source = self.config.get("query_mesh_source", "mesh")
        problem_source = self.config.get("query_problem_source", "problems")
        phrase_source = self.config.get("query_phrase_source", "anatomy_pathology_phrase")
        mesh = query_sample.get(mesh_source, query_sample.get("MeSH", query_sample.get("mesh", "")))
        problems = query_sample.get(problem_source, query_sample.get("Problems", query_sample.get("problems", "")))
        phrase = query_sample.get(phrase_source, "")
        if not phrase:
            phrase = " | ".join([_text(mesh), _text(problems), _text(query_sample.get("impression", ""))[:300]])
        return _tokens(mesh), _tokens(problems), _tokens(phrase)

    def retrieve(self, query_sample: dict, top_k: int) -> list[dict]:
        query_mesh, query_problems, query_phrase = self._query_tokens(query_sample)
        mesh_scores = np.asarray([_jaccard(tokens, query_mesh) for tokens in self.support_mesh_tokens], dtype="float32")
        problem_scores = np.asarray([_jaccard(tokens, query_problems) for tokens in self.support_problem_tokens], dtype="float32")
        phrase_scores = np.asarray([_jaccard(tokens, query_phrase) for tokens in self.support_phrase_tokens], dtype="float32")

        active = [
            (mesh_scores, float(self.config.get("w_mesh", 0.45))),
            (problem_scores, float(self.config.get("w_problem", 0.35))),
            (phrase_scores, float(self.config.get("w_phrase", 0.20))),
        ]

        label_scores = None
        if self.config.get("use_label_vector", True) and self.label_vectors is not None:
            labels = _label_dict(query_sample.get("chexbert_labels_binary"))
            query_labels = np.asarray([labels[label] for label in CHEXBERT_LABELS], dtype="float32")
            label_scores = _label_jaccard_scores(self.label_vectors, query_labels)
            active.append((label_scores, float(self.config.get("w_label", 0.0))))

        weight_sum = sum(w for _, w in active if w > 0) or 1.0
        total_scores = sum((w / weight_sum) * s for s, w in active if w > 0)

        candidate_mask = np.ones(len(self.metadata), dtype=bool)
        query_uid = str(query_sample.get("uid", ""))
        if "uid" in self.metadata.columns and query_uid:
            candidate_mask &= self.metadata["uid"].astype(str).to_numpy() != query_uid

        min_score = float(self.config.get("min_mesh_problem_score", 0.0))
        if min_score > 0:
            score_mask = total_scores >= min_score
            if score_mask.any():
                candidate_mask &= score_mask

        candidate_indices = np.flatnonzero(candidate_mask)
        if len(candidate_indices) == 0:
            candidate_indices = np.arange(len(self.metadata))

        ranked = candidate_indices[np.argsort(total_scores[candidate_indices])[::-1]][:top_k]
        rows: list[dict] = []
        for rank, idx in enumerate(ranked, start=1):
            row = self.metadata.iloc[int(idx)].to_dict()
            row["rank"] = rank
            row["retrieval_mode"] = "mesh_problem_oracle"
            row["retrieval_score"] = float(total_scores[idx])
            row["mesh_similarity"] = float(mesh_scores[idx])
            row["problem_similarity"] = float(problem_scores[idx])
            row["phrase_similarity"] = float(phrase_scores[idx])
            row["label_similarity"] = float(label_scores[idx]) if label_scores is not None else None
            row["query_label_source"] = "gt_chexbert_oracle" if label_scores is not None else "none"
            row["leakage_note"] = "Controlled oracle retrieval using query MeSH/Problems; not final no-leakage Vision-RAG."
            rows.append(row)
        return rows
