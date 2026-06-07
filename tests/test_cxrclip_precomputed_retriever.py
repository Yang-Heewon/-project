from __future__ import annotations

import pickle

import numpy as np
import pandas as pd

from vision_rag_cxr.data.labeler_chexbert import CHEXBERT_LABELS
from vision_rag_cxr.rag.cxrclip_precomputed_retriever import CXRClipPrecomputedRetriever


def _row(uid: int, image_id: str, view_type: str, vector: list[float], positives: set[str]) -> dict:
    row = {
        "uid": uid,
        "image_id": image_id,
        "view_type": view_type,
        "MeSH": "Opacity/lung" if "Lung Opacity" in positives else "normal",
        "Problems": "Opacity" if "Lung Opacity" in positives else "normal",
        "findings": "findings text",
        "impression": "impression text",
        "embedding_vector": np.asarray(vector, dtype="float32"),
    }
    for label in CHEXBERT_LABELS:
        row[label] = 1 if label in positives else 0
    return row


def test_cxrclip_precomputed_retriever_returns_unique_related_uids(tmp_path):
    database = pd.DataFrame(
        [
            _row(1, "db_1_frontal.png", "Frontal", [1.0, 0.0], {"Lung Opacity"}),
            _row(1, "db_1_lateral.png", "Lateral", [0.9, 0.1], {"Lung Opacity"}),
            _row(2, "db_2_frontal.png", "Frontal", [0.0, 1.0], {"Cardiomegaly"}),
        ]
    )
    queries = pd.DataFrame([_row(10, "q_10.png", "Frontal", [0.95, 0.05], {"Lung Opacity"})])
    db_path = tmp_path / "db.pkl"
    query_path = tmp_path / "query.pkl"
    with db_path.open("wb") as f:
        pickle.dump(database, f)
    with query_path.open("wb") as f:
        pickle.dump(queries, f)

    retriever = CXRClipPrecomputedRetriever.from_config(
        {
            "database_path": str(db_path),
            "query_path": str(query_path),
            "image_root": str(tmp_path),
            "top_k": 2,
            "unique_uids": True,
        }
    )
    rows = retriever.retrieve({"uid": 10}, top_k=2)

    assert [row["uid"] for row in rows] == [1, 2]
    assert rows[0]["retrieval_mode"] == "cxrclip_precomputed"
    assert rows[0]["frontal_path"].endswith("db_1_frontal.png")
