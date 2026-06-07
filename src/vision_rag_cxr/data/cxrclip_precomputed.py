"""Prepare paired experiment rows from precomputed CXR-CLIP RAG pickles."""

from __future__ import annotations

import json
import pickle
from pathlib import Path
from typing import Any

import pandas as pd

from vision_rag_cxr.data.labeler_chexbert import CHEXBERT_LABELS
from vision_rag_cxr.utils.io import ensure_dir


def load_cxrclip_pickle(path: str | Path) -> pd.DataFrame:
    """Load a CXR-CLIP pickle and verify that it contains a DataFrame."""
    path = Path(path)
    with path.open("rb") as f:
        obj = pickle.load(f)
    if not isinstance(obj, pd.DataFrame):
        raise TypeError(f"Expected pandas.DataFrame pickle: {path}")
    return obj.reset_index(drop=True)


def labels_json_from_row(row: pd.Series) -> str:
    """Convert CXR-CLIP label columns into canonical CheXbert-label JSON."""
    labels = {}
    for label in CHEXBERT_LABELS:
        value = row.get(label, 0)
        try:
            labels[label] = 1 if int(float(value)) == 1 else 0
        except Exception:
            labels[label] = 0
    return json.dumps(labels, ensure_ascii=False)


def image_path(image_root: str | Path, image_id: Any) -> str:
    return str(Path(image_root) / str(image_id))


def _pick_view_path(group: pd.DataFrame, image_root: str | Path, view_names: set[str]) -> str:
    for _, row in group.iterrows():
        if str(row.get("view_type", "")).strip().lower() in view_names:
            return image_path(image_root, row["image_id"])
    return ""


def grouped_uid_rows(df: pd.DataFrame, split: str, image_root: str | Path) -> list[dict[str, Any]]:
    """Collapse image-level CXR-CLIP rows into one VLM experiment row per UID."""
    rows = []
    for uid, group in df.groupby("uid", sort=True):
        group = group.reset_index(drop=True)
        first = group.iloc[0]
        frontal_path = _pick_view_path(group, image_root, {"frontal", "pa", "ap"})
        lateral_path = _pick_view_path(group, image_root, {"lateral", "lat"})
        if not frontal_path:
            frontal_path = image_path(image_root, first["image_id"])
        all_paths = [image_path(image_root, image_id) for image_id in group["image_id"].tolist()]
        rows.append(
            {
                "uid": uid,
                "frontal_path": frontal_path,
                "lateral_path": lateral_path,
                "num_images_for_uid": int(len(group)),
                "all_image_paths": json.dumps(all_paths, ensure_ascii=False),
                "image_description": "CXR-CLIP precomputed image-level rows collapsed by UID",
                "indication": "",
                "comparison": "",
                "findings": str(first.get("findings", "") or ""),
                "impression": str(first.get("impression", "") or ""),
                "mesh": str(first.get("MeSH", "") or ""),
                "problems": str(first.get("Problems", "") or ""),
                "MeSH": str(first.get("MeSH", "") or ""),
                "Problems": str(first.get("Problems", "") or ""),
                "label_text_used": str(first.get("impression", "") or first.get("findings", "") or ""),
                "primary_label_source": "cxrclip_pickle_columns",
                "secondary_label_source": "cxrclip_pickle_report_text",
                "auxiliary_audit_source": "cxrclip_pickle_mesh_problems",
                "label_space": "CheXpert/CheXbert 14 labels",
                "uncertain_policy": "precomputed_binary",
                "chexbert_labels_binary": labels_json_from_row(first),
                "chexbert_labels_raw": labels_json_from_row(first),
                "mesh_problem_labels": labels_json_from_row(first),
                "anatomy_pathology_phrase": " | ".join(
                    x
                    for x in [
                        str(first.get("MeSH", "") or ""),
                        str(first.get("Problems", "") or ""),
                        str(first.get("impression", "") or "")[:300],
                    ]
                    if x.strip()
                ),
                "split": split,
                "seed": 0,
            }
        )
    return rows


def prepare_cxrclip_split(config: dict[str, Any]) -> dict[str, Path]:
    """Create a support/inference split CSV from pre-split CXR-CLIP pickles."""
    database_path = Path(config["database_path"])
    query_path = Path(config["query_path"])
    image_root = Path(config.get("image_root", "data/indiana/images/images_normalized"))
    output_dir = ensure_dir(config.get("output_dir", "outputs/cxrclip_precomputed"))
    output_csv = Path(config.get("output_csv", output_dir / "split_seed_0.csv"))

    database = load_cxrclip_pickle(database_path)
    queries = load_cxrclip_pickle(query_path)

    required = ["uid", "image_id", "view_type", "findings", "impression", "MeSH", "Problems", *CHEXBERT_LABELS]
    for name, df in [("database", database), ("query", queries)]:
        missing = [col for col in required if col not in df.columns]
        if missing:
            raise ValueError(f"{name} pickle is missing required columns: {missing}")

    rows = grouped_uid_rows(database, split="support", image_root=image_root)
    rows.extend(grouped_uid_rows(queries, split="inference", image_root=image_root))
    split_df = pd.DataFrame(rows)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    split_df.to_csv(output_csv, index=False)

    summary = {
        "database_path": str(database_path),
        "query_path": str(query_path),
        "image_root": str(image_root),
        "output_csv": str(output_csv),
        "support_image_rows": int(len(database)),
        "inference_image_rows": int(len(queries)),
        "support_uid_rows": int((split_df["split"] == "support").sum()),
        "inference_uid_rows": int((split_df["split"] == "inference").sum()),
    }
    summary_path = output_dir / "split_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return {"split_csv": output_csv, "summary": summary_path}
