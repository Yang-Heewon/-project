"""Retriever for precomputed CXR-CLIP RAG pickles."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from vision_rag_cxr.data.cxrclip_precomputed import image_path, labels_json_from_row, load_cxrclip_pickle


def _stack_embeddings(df: pd.DataFrame, column: str) -> np.ndarray:
    vectors = [np.asarray(value, dtype="float32").reshape(-1) for value in df[column]]
    if not vectors:
        raise ValueError("No embeddings found in CXR-CLIP pickle.")
    dim = vectors[0].shape[0]
    if any(vec.shape[0] != dim for vec in vectors):
        raise ValueError("CXR-CLIP embedding vectors have inconsistent dimensions.")
    return np.vstack(vectors).astype("float32")


def _normalize(matrix: np.ndarray) -> np.ndarray:
    return matrix / (np.linalg.norm(matrix, axis=1, keepdims=True) + 1e-8)


def _view_priority(view_type: Any) -> int:
    view = str(view_type or "").lower()
    if view in {"frontal", "pa", "ap"}:
        return 0
    if view in {"lateral", "lat"}:
        return 1
    return 2


def _py_scalar(value: Any) -> Any:
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    return value


class CXRClipPrecomputedRetriever:
    """Return related examples using stored CXR-CLIP image embeddings.

    This retriever is intentionally image-embedding only. It uses the query embedding stored in
    ``rag_test_query_cxr-clip.pkl`` instead of re-encoding the image, then returns support cases
    from ``rag_database_cxr-clip.pkl``.
    """

    def __init__(self, database: pd.DataFrame, queries: pd.DataFrame, config: dict[str, Any]):
        self.database = database.reset_index(drop=True)
        self.queries = queries.reset_index(drop=True)
        self.config = config
        self.embedding_column = config.get("embedding_column", "embedding_vector")
        self.image_root = Path(config.get("image_root", "data/indiana/images/images_normalized"))
        self.unique_uids = bool(config.get("unique_uids", True))
        self.exclude_same_uid = bool(config.get("exclude_same_uid", True))
        self.query_view_policy = str(config.get("query_view_policy", "frontal_then_mean")).lower()

        self.db_embeddings = _normalize(_stack_embeddings(self.database, self.embedding_column))
        self.db_uids = self.database["uid"].astype(str).to_numpy()
        self.query_by_uid = self._build_query_lookup()
        self.paths_by_uid = self._build_paths_lookup(self.database)

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "CXRClipPrecomputedRetriever":
        database = load_cxrclip_pickle(config["database_path"])
        queries = load_cxrclip_pickle(config["query_path"])
        return cls(database, queries, config)

    def _build_query_lookup(self) -> dict[str, np.ndarray]:
        lookup: dict[str, np.ndarray] = {}
        for uid, group in self.queries.groupby("uid", sort=False):
            group = group.copy()
            group["_view_priority"] = group["view_type"].map(_view_priority)
            group = group.sort_values("_view_priority")
            embeddings = _stack_embeddings(group, self.embedding_column)
            if self.query_view_policy in {"mean", "average", "avg"}:
                query = embeddings.mean(axis=0)
            else:
                query = embeddings[0]
            lookup[str(uid)] = query.astype("float32")
        return lookup

    def _build_paths_lookup(self, df: pd.DataFrame) -> dict[str, dict[str, str]]:
        lookup = {}
        for uid, group in df.groupby("uid", sort=False):
            paths = {"frontal_path": "", "lateral_path": ""}
            for _, row in group.iterrows():
                view = str(row.get("view_type", "")).lower()
                path = image_path(self.image_root, row["image_id"])
                if view in {"frontal", "pa", "ap"} and not paths["frontal_path"]:
                    paths["frontal_path"] = path
                elif view in {"lateral", "lat"} and not paths["lateral_path"]:
                    paths["lateral_path"] = path
            if not paths["frontal_path"] and len(group):
                paths["frontal_path"] = image_path(self.image_root, group.iloc[0]["image_id"])
            lookup[str(uid)] = paths
        return lookup

    def _row_to_context(self, row: pd.Series, rank: int, score: float) -> dict[str, Any]:
        uid = str(row["uid"])
        paths = self.paths_by_uid.get(uid, {})
        context = row.to_dict()
        context = {key: _py_scalar(value) for key, value in context.items()}
        context.update(
            {
                "uid": _py_scalar(row["uid"]),
                "frontal_path": paths.get("frontal_path", ""),
                "lateral_path": paths.get("lateral_path", ""),
                "chexbert_labels_binary": labels_json_from_row(row),
                "chexbert_labels_raw": labels_json_from_row(row),
                "rank": rank,
                "retrieval_mode": "cxrclip_precomputed",
                "retrieval_score": float(score),
                "image_similarity": float(score),
                "text_similarity": None,
                "label_similarity": None,
                "query_label_source": "none",
            }
        )
        context.pop(self.embedding_column, None)
        return context

    def retrieve(self, query_sample: dict, top_k: int) -> list[dict]:
        query_uid = str(query_sample.get("uid", ""))
        query = self.query_by_uid.get(query_uid)
        if query is None:
            policy = str(self.config.get("missing_query_policy", "raise")).lower()
            if policy in {"skip", "empty"}:
                return []
            raise KeyError(
                f"No CXR-CLIP query embedding found for uid={query_uid}. "
                "Build the experiment split from rag_test_query_cxr-clip.pkl or set missing_query_policy: skip."
            )

        query = query.reshape(1, -1).astype("float32")
        query = _normalize(query)
        scores = (query @ self.db_embeddings.T)[0]
        if self.exclude_same_uid and query_uid:
            scores[self.db_uids == query_uid] = -np.inf

        candidate_count = min(len(scores), max(int(top_k) * 8, int(top_k)))
        candidate_idx = np.argpartition(-scores, kth=candidate_count - 1)[:candidate_count]
        candidate_idx = candidate_idx[np.argsort(scores[candidate_idx])[::-1]]

        rows = []
        seen_uids: set[str] = set()
        for idx in candidate_idx:
            row = self.database.iloc[int(idx)]
            uid = str(row["uid"])
            if self.unique_uids and uid in seen_uids:
                continue
            if self.exclude_same_uid and uid == query_uid:
                continue
            seen_uids.add(uid)
            rows.append(self._row_to_context(row, rank=len(rows) + 1, score=float(scores[int(idx)])))
            if len(rows) >= top_k:
                break

        if len(rows) < top_k and self.unique_uids:
            order = np.argsort(scores)[::-1]
            for idx in order:
                row = self.database.iloc[int(idx)]
                uid = str(row["uid"])
                if uid in seen_uids or (self.exclude_same_uid and uid == query_uid):
                    continue
                seen_uids.add(uid)
                rows.append(self._row_to_context(row, rank=len(rows) + 1, score=float(scores[int(idx)])))
                if len(rows) >= top_k:
                    break
        return rows


def dump_context_examples(examples: list[dict]) -> str:
    """Small helper useful while debugging prompt payloads."""
    return json.dumps(examples, ensure_ascii=False, indent=2)
