from __future__ import annotations

import pickle

import numpy as np
import pandas as pd

from vision_rag_cxr.data.labeler_chexbert import CHEXBERT_LABELS
from vision_rag_cxr.evaluation.cxrclip_retrieval import CXRClipRetrievalEvaluator


def _row(uid: int, image_id: str, vector: list[float], positives: set[str]) -> dict:
    row = {
        "uid": uid,
        "image_id": image_id,
        "view_type": "Frontal",
        "MeSH": "Opacity/lung" if "Lung Opacity" in positives else "normal",
        "Problems": "Opacity" if "Lung Opacity" in positives else "normal",
        "findings": "test findings",
        "impression": "test impression",
        "embedding_vector": np.asarray(vector, dtype="float32"),
    }
    for label in CHEXBERT_LABELS:
        row[label] = 1 if label in positives else 0
    return row


def test_cxrclip_retrieval_evaluator_writes_expected_top_hit(tmp_path):
    database = pd.DataFrame(
        [
            _row(1, "db_1.png", [1.0, 0.0], {"Lung Opacity"}),
            _row(2, "db_2.png", [0.0, 1.0], {"Cardiomegaly"}),
        ]
    )
    queries = pd.DataFrame(
        [
            _row(10, "q_1.png", [0.9, 0.1], {"Lung Opacity"}),
        ]
    )
    db_path = tmp_path / "db.pkl"
    query_path = tmp_path / "query.pkl"
    with db_path.open("wb") as f:
        pickle.dump(database, f)
    with query_path.open("wb") as f:
        pickle.dump(queries, f)

    paths = CXRClipRetrievalEvaluator(
        {
            "database_path": str(db_path),
            "query_path": str(query_path),
            "output_dir": str(tmp_path / "out"),
            "top_ks": [1],
        }
    ).run()

    neighbors = pd.read_csv(paths["retrieved_neighbors"])
    aggregate = pd.read_csv(paths["aggregate_metrics"])

    assert neighbors.iloc[0]["retrieved_uid"] == 1
    assert aggregate.iloc[0]["mean_label_jaccard"] == 1.0
    assert aggregate.iloc[0]["mean_abnormal_label_recall"] == 1.0
