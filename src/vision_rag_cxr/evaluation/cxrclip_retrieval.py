"""Evaluate retrieval quality for precomputed CXR-CLIP RAG pickles."""

from __future__ import annotations

import json
import pickle
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from vision_rag_cxr.data.labeler_chexbert import CHEXBERT_LABELS
from vision_rag_cxr.utils.io import ensure_dir


DEFAULT_TOP_KS = (1, 3, 5, 10)
DEFAULT_EMBEDDING_COLUMN = "embedding_vector"
TEXT_COLUMNS = ("findings", "impression", "MeSH", "Problems")


def parse_top_ks(value: Any) -> tuple[int, ...]:
    """Parse top-k config from YAML/list/CLI string."""
    if value is None:
        return DEFAULT_TOP_KS
    if isinstance(value, int):
        values = [value]
    elif isinstance(value, str):
        values = [int(x.strip()) for x in value.split(",") if x.strip()]
    else:
        values = [int(x) for x in value]
    values = sorted({x for x in values if x > 0})
    if not values:
        raise ValueError("top_ks must contain at least one positive integer.")
    return tuple(values)


def _read_pickle_dataframe(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    with path.open("rb") as f:
        obj = pickle.load(f)
    if not isinstance(obj, pd.DataFrame):
        raise TypeError(f"Expected a pandas.DataFrame pickle: {path}")
    return obj.reset_index(drop=True)


def _require_columns(df: pd.DataFrame, columns: list[str], name: str) -> None:
    missing = [col for col in columns if col not in df.columns]
    if missing:
        raise ValueError(f"{name} is missing required columns: {missing}")


def _stack_embeddings(df: pd.DataFrame, column: str) -> np.ndarray:
    vectors = []
    expected_dim = None
    for idx, value in enumerate(df[column]):
        arr = np.asarray(value, dtype="float32").reshape(-1)
        if expected_dim is None:
            expected_dim = arr.shape[0]
        if arr.shape[0] != expected_dim:
            raise ValueError(
                f"Embedding dim mismatch at row {idx}: expected {expected_dim}, got {arr.shape[0]}"
            )
        vectors.append(arr)
    if not vectors:
        raise ValueError("No embeddings found.")
    return np.vstack(vectors).astype("float32")


def _l2_normalize(matrix: np.ndarray) -> np.ndarray:
    return matrix / (np.linalg.norm(matrix, axis=1, keepdims=True) + 1e-8)


def _to_binary_label(value: Any) -> int:
    if value is None:
        return 0
    try:
        if pd.isna(value):
            return 0
    except ValueError:
        return 0
    return 1 if int(float(value)) == 1 else 0


def _label_matrix(df: pd.DataFrame) -> np.ndarray:
    return np.asarray(
        [[_to_binary_label(row.get(label, 0)) for label in CHEXBERT_LABELS] for _, row in df.iterrows()],
        dtype="int8",
    )


def _positive_label_names(labels: np.ndarray, include_no_finding: bool = True) -> list[str]:
    names = []
    for label, value in zip(CHEXBERT_LABELS, labels):
        if not include_no_finding and label == "No Finding":
            continue
        if int(value) == 1:
            names.append(label)
    return names


def _label_jaccard(a: np.ndarray, b: np.ndarray, include_no_finding: bool = True) -> float:
    aset = set(_positive_label_names(a, include_no_finding=include_no_finding))
    bset = set(_positive_label_names(b, include_no_finding=include_no_finding))
    if not aset and not bset:
        return 1.0
    return len(aset & bset) / max(len(aset | bset), 1)


def _abnormal_label_recall(query: np.ndarray, retrieved: np.ndarray) -> float:
    query_pos = set(_positive_label_names(query, include_no_finding=False))
    if not query_pos:
        return float("nan")
    retrieved_pos = set(_positive_label_names(retrieved, include_no_finding=False))
    return len(query_pos & retrieved_pos) / max(len(query_pos), 1)


def _union_abnormal_label_recall(query: np.ndarray, retrieved_rows: np.ndarray) -> float:
    query_pos = set(_positive_label_names(query, include_no_finding=False))
    if not query_pos:
        return float("nan")
    retrieved_pos: set[str] = set()
    for row in retrieved_rows:
        retrieved_pos.update(_positive_label_names(row, include_no_finding=False))
    return len(query_pos & retrieved_pos) / max(len(query_pos), 1)


def _exact_label_hit(query: np.ndarray, retrieved_rows: np.ndarray) -> float:
    query_set = set(_positive_label_names(query, include_no_finding=True))
    for row in retrieved_rows:
        if set(_positive_label_names(row, include_no_finding=True)) == query_set:
            return 1.0
    return 0.0


def _term_set(value: Any) -> set[str]:
    text = str(value or "").strip().lower()
    if not text or text == "nan":
        return set()
    return {term.strip() for term in re.split(r"[;|,]", text) if term.strip()}


def _jaccard_sets(a: set[str], b: set[str]) -> float:
    if not a and not b:
        return 1.0
    return len(a & b) / max(len(a | b), 1)


def _finite_mean(values: np.ndarray | list[float]) -> float:
    arr = np.asarray(values, dtype="float32")
    arr = arr[np.isfinite(arr)]
    if len(arr) == 0:
        return float("nan")
    return float(arr.mean())


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_json_safe(v) for v in value]
    if isinstance(value, tuple):
        return [_json_safe(v) for v in value]
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def _row_text(row: pd.Series, column: str) -> str:
    return str(row.get(column, "") or "")


class CXRClipRetrievalEvaluator:
    """Run CXR-CLIP embedding retrieval and write experiment artifacts."""

    def __init__(self, config: dict[str, Any]):
        self.config = dict(config)
        self.database_path = Path(self.config["database_path"])
        self.query_path = Path(self.config["query_path"])
        self.output_dir = ensure_dir(self.config.get("output_dir", "outputs/cxrclip_retrieval_eval"))
        self.embedding_column = self.config.get("embedding_column", DEFAULT_EMBEDDING_COLUMN)
        self.top_ks = parse_top_ks(self.config.get("top_ks", DEFAULT_TOP_KS))
        self.max_k = max(self.top_ks)
        self.exclude_same_uid = bool(self.config.get("exclude_same_uid", True))
        self.normalize_embeddings = bool(self.config.get("normalize_embeddings", True))
        self.batch_size = int(self.config.get("batch_size", 128))
        self.max_queries = self.config.get("max_queries")

    def run(self) -> dict[str, Path]:
        database = _read_pickle_dataframe(self.database_path)
        queries = _read_pickle_dataframe(self.query_path)
        if self.max_queries is not None:
            queries = queries.head(int(self.max_queries)).reset_index(drop=True)

        required = ["uid", "image_id", "view_type", self.embedding_column, *CHEXBERT_LABELS]
        _require_columns(database, required, "database")
        _require_columns(queries, required, "queries")

        db_embeddings = _stack_embeddings(database, self.embedding_column)
        query_embeddings = _stack_embeddings(queries, self.embedding_column)
        if db_embeddings.shape[1] != query_embeddings.shape[1]:
            raise ValueError(
                "Embedding dim mismatch between database and query files: "
                f"{db_embeddings.shape[1]} != {query_embeddings.shape[1]}"
            )
        if self.normalize_embeddings:
            db_embeddings = _l2_normalize(db_embeddings)
            query_embeddings = _l2_normalize(query_embeddings)

        db_labels = _label_matrix(database)
        query_labels = _label_matrix(queries)
        db_mesh = [_term_set(value) for value in database.get("MeSH", pd.Series([""] * len(database)))]
        query_mesh = [_term_set(value) for value in queries.get("MeSH", pd.Series([""] * len(queries)))]
        db_problems = [_term_set(value) for value in database.get("Problems", pd.Series([""] * len(database)))]
        query_problems = [_term_set(value) for value in queries.get("Problems", pd.Series([""] * len(queries)))]

        top_indices, top_scores = self._search(
            db_embeddings=db_embeddings,
            query_embeddings=query_embeddings,
            database=database,
            queries=queries,
        )

        per_query_rows: list[dict[str, Any]] = []
        retrieved_rows: list[dict[str, Any]] = []
        context_rows: list[dict[str, Any]] = []

        for query_idx, query_row in queries.iterrows():
            q_labels = query_labels[query_idx]
            q_indices = top_indices[query_idx]
            q_scores = top_scores[query_idx]

            context_hits = []
            for rank, (db_idx, score) in enumerate(zip(q_indices, q_scores), start=1):
                db_idx = int(db_idx)
                db_row = database.iloc[db_idx]
                retrieved_label = db_labels[db_idx]
                label_j = _label_jaccard(q_labels, retrieved_label)
                mesh_j = _jaccard_sets(query_mesh[query_idx], db_mesh[db_idx])
                problem_j = _jaccard_sets(query_problems[query_idx], db_problems[db_idx])
                retrieved_record = {
                    "query_index": int(query_idx),
                    "query_uid": query_row["uid"],
                    "query_image_id": query_row["image_id"],
                    "query_view_type": query_row["view_type"],
                    "rank": rank,
                    "score": float(score),
                    "retrieved_index": db_idx,
                    "retrieved_uid": db_row["uid"],
                    "retrieved_image_id": db_row["image_id"],
                    "retrieved_view_type": db_row["view_type"],
                    "retrieved_label_jaccard": label_j,
                    "retrieved_abnormal_label_recall": _abnormal_label_recall(q_labels, retrieved_label),
                    "retrieved_mesh_jaccard": mesh_j,
                    "retrieved_problems_jaccard": problem_j,
                    "retrieved_positive_labels": "|".join(_positive_label_names(retrieved_label)),
                    "retrieved_MeSH": _row_text(db_row, "MeSH"),
                    "retrieved_Problems": _row_text(db_row, "Problems"),
                    "retrieved_findings": _row_text(db_row, "findings"),
                    "retrieved_impression": _row_text(db_row, "impression"),
                }
                retrieved_rows.append(retrieved_record)
                context_hits.append(
                    {
                        "rank": rank,
                        "score": float(score),
                        "uid": db_row["uid"],
                        "image_id": db_row["image_id"],
                        "view_type": db_row["view_type"],
                        "positive_labels": retrieved_record["retrieved_positive_labels"],
                        "MeSH": retrieved_record["retrieved_MeSH"],
                        "Problems": retrieved_record["retrieved_Problems"],
                        "findings": retrieved_record["retrieved_findings"],
                        "impression": retrieved_record["retrieved_impression"],
                    }
                )

            query_metric = {
                "query_index": int(query_idx),
                "query_uid": query_row["uid"],
                "query_image_id": query_row["image_id"],
                "query_view_type": query_row["view_type"],
                "query_positive_labels": "|".join(_positive_label_names(q_labels)),
                "query_abnormal_positive_labels": "|".join(_positive_label_names(q_labels, include_no_finding=False)),
                "query_MeSH": _row_text(query_row, "MeSH"),
                "query_Problems": _row_text(query_row, "Problems"),
            }

            for k in self.top_ks:
                k_indices = q_indices[:k]
                k_scores = q_scores[:k]
                k_labels = db_labels[k_indices]
                label_jaccards = [_label_jaccard(q_labels, labels) for labels in k_labels]
                mesh_jaccards = [_jaccard_sets(query_mesh[query_idx], db_mesh[int(i)]) for i in k_indices]
                problem_jaccards = [_jaccard_sets(query_problems[query_idx], db_problems[int(i)]) for i in k_indices]
                same_uid = [
                    str(database.iloc[int(i)]["uid"]) == str(query_row["uid"])
                    for i in k_indices
                ]
                query_metric.update(
                    {
                        f"mean_similarity_at_{k}": _finite_mean(k_scores),
                        f"mean_label_jaccard_at_{k}": _finite_mean(label_jaccards),
                        f"exact_label_set_hit_at_{k}": _exact_label_hit(q_labels, k_labels),
                        f"abnormal_label_recall_at_{k}": _union_abnormal_label_recall(q_labels, k_labels),
                        f"mean_mesh_jaccard_at_{k}": _finite_mean(mesh_jaccards),
                        f"mean_problems_jaccard_at_{k}": _finite_mean(problem_jaccards),
                        f"same_uid_rate_at_{k}": float(np.mean(same_uid)) if same_uid else 0.0,
                    }
                )

            per_query_rows.append(query_metric)
            context_rows.append(
                {
                    "query": {
                        "uid": query_row["uid"],
                        "image_id": query_row["image_id"],
                        "view_type": query_row["view_type"],
                        "positive_labels": query_metric["query_positive_labels"],
                        "MeSH": query_metric["query_MeSH"],
                        "Problems": query_metric["query_Problems"],
                        "findings": _row_text(query_row, "findings"),
                        "impression": _row_text(query_row, "impression"),
                    },
                    "retrieved": context_hits,
                }
            )

        per_query_df = pd.DataFrame(per_query_rows)
        retrieved_df = pd.DataFrame(retrieved_rows)
        aggregate_df = self._aggregate(per_query_df, database, queries, db_embeddings.shape[1])

        per_query_path = self.output_dir / "per_query_metrics.csv"
        retrieved_path = self.output_dir / "retrieved_neighbors.csv"
        aggregate_path = self.output_dir / "aggregate_metrics.csv"
        contexts_path = self.output_dir / f"rag_contexts_top{self.max_k}.jsonl"
        summary_path = self.output_dir / "run_summary.json"
        config_path = self.output_dir / "config_used.json"

        per_query_df.to_csv(per_query_path, index=False)
        retrieved_df.to_csv(retrieved_path, index=False)
        aggregate_df.to_csv(aggregate_path, index=False)
        with contexts_path.open("w", encoding="utf-8") as f:
            for row in context_rows:
                f.write(json.dumps(_json_safe(row), ensure_ascii=False) + "\n")

        summary = {
            "experiment_name": self.config.get("experiment_name", "cxrclip_retrieval_eval"),
            "database_path": self.database_path,
            "query_path": self.query_path,
            "output_dir": self.output_dir,
            "database_count": len(database),
            "query_count": len(queries),
            "embedding_dim": int(db_embeddings.shape[1]),
            "top_ks": self.top_ks,
            "exclude_same_uid": self.exclude_same_uid,
            "metrics_by_k": {
                str(int(row["k"])): {key: row[key] for key in aggregate_df.columns if key != "k"}
                for _, row in aggregate_df.iterrows()
            },
        }
        summary_path.write_text(json.dumps(_json_safe(summary), indent=2, ensure_ascii=False), encoding="utf-8")
        config_path.write_text(json.dumps(_json_safe(self.config), indent=2, ensure_ascii=False), encoding="utf-8")

        return {
            "aggregate_metrics": aggregate_path,
            "per_query_metrics": per_query_path,
            "retrieved_neighbors": retrieved_path,
            "rag_contexts": contexts_path,
            "run_summary": summary_path,
            "config_used": config_path,
        }

    def _search(
        self,
        db_embeddings: np.ndarray,
        query_embeddings: np.ndarray,
        database: pd.DataFrame,
        queries: pd.DataFrame,
    ) -> tuple[np.ndarray, np.ndarray]:
        db_count = len(database)
        if db_count == 0:
            raise ValueError("Database is empty.")
        k = min(self.max_k, db_count)
        all_indices = []
        all_scores = []
        db_uids = database["uid"].astype(str).to_numpy()
        query_uids = queries["uid"].astype(str).to_numpy()

        for start in range(0, len(queries), self.batch_size):
            end = min(start + self.batch_size, len(queries))
            scores = query_embeddings[start:end] @ db_embeddings.T
            if self.exclude_same_uid:
                for row_offset, query_uid in enumerate(query_uids[start:end]):
                    scores[row_offset, db_uids == query_uid] = -np.inf
            partition = np.argpartition(-scores, kth=k - 1, axis=1)[:, :k]
            partition_scores = np.take_along_axis(scores, partition, axis=1)
            order = np.argsort(-partition_scores, axis=1)
            batch_indices = np.take_along_axis(partition, order, axis=1)
            batch_scores = np.take_along_axis(partition_scores, order, axis=1)
            all_indices.append(batch_indices)
            all_scores.append(batch_scores)

        return np.vstack(all_indices), np.vstack(all_scores)

    def _aggregate(
        self,
        per_query_df: pd.DataFrame,
        database: pd.DataFrame,
        queries: pd.DataFrame,
        embedding_dim: int,
    ) -> pd.DataFrame:
        rows = []
        for k in self.top_ks:
            rows.append(
                {
                    "k": k,
                    "database_count": len(database),
                    "query_count": len(queries),
                    "embedding_dim": embedding_dim,
                    "mean_similarity": per_query_df[f"mean_similarity_at_{k}"].mean(),
                    "mean_label_jaccard": per_query_df[f"mean_label_jaccard_at_{k}"].mean(),
                    "median_label_jaccard": per_query_df[f"mean_label_jaccard_at_{k}"].median(),
                    "exact_label_set_hit_rate": per_query_df[f"exact_label_set_hit_at_{k}"].mean(),
                    "mean_abnormal_label_recall": per_query_df[f"abnormal_label_recall_at_{k}"].mean(),
                    "abnormal_query_count": per_query_df[f"abnormal_label_recall_at_{k}"].notna().sum(),
                    "mean_mesh_jaccard": per_query_df[f"mean_mesh_jaccard_at_{k}"].mean(),
                    "mean_problems_jaccard": per_query_df[f"mean_problems_jaccard_at_{k}"].mean(),
                    "same_uid_rate": per_query_df[f"same_uid_rate_at_{k}"].mean(),
                }
            )
        return pd.DataFrame(rows)
