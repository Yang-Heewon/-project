"""Canonical CXR sample schema used by the plug-and-play pipeline."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

import pandas as pd

from vision_rag_cxr.data.labeler_chexbert import CHEXBERT_LABELS


REQUIRED_CANONICAL_COLUMNS = [
    "uid",
    "frontal_path",
    "impression",
    "chexbert_labels_binary",
]

OPTIONAL_CANONICAL_COLUMNS = [
    "lateral_path",
    "findings",
    "mesh",
    "problems",
    "MeSH",
    "Problems",
    "anatomy_pathology_phrase",
    "all_image_paths",
    "image_description",
    "indication",
    "comparison",
    "chexbert_labels_raw",
    "mesh_problem_labels",
]


def empty_label_dict() -> dict[str, int]:
    return {label: 0 for label in CHEXBERT_LABELS}


def normalize_label_dict(value) -> dict[str, int]:
    """Normalize a JSON/dict label value to the fixed CheXbert label order."""
    if isinstance(value, dict):
        parsed = value
    else:
        text = "" if value is None or pd.isna(value) else str(value).strip()
        if not text:
            parsed = {}
        else:
            try:
                parsed = json.loads(text)
            except Exception as exc:
                raise ValueError(f"Invalid chexbert_labels_binary JSON: {text[:200]}") from exc
    return {label: int(parsed.get(label, 0)) for label in CHEXBERT_LABELS}


def validate_canonical_samples(df: pd.DataFrame, *, require_image_paths: bool = True) -> None:
    """Validate the minimal contract expected by split/RAG/generation stages."""
    missing = [col for col in REQUIRED_CANONICAL_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"Canonical dataset is missing required columns: {missing}")

    if df["uid"].isna().any() or df["uid"].astype(str).str.strip().eq("").any():
        raise ValueError("Canonical dataset contains empty uid values.")

    if require_image_paths:
        missing_images = df["frontal_path"].isna() | df["frontal_path"].astype(str).str.strip().eq("")
        if missing_images.any():
            raise ValueError(f"Canonical dataset contains {int(missing_images.sum())} empty frontal_path values.")
        absent = [p for p in df["frontal_path"].astype(str).tolist() if p and not Path(p).exists()]
        if absent:
            preview = ", ".join(absent[:3])
            raise FileNotFoundError(f"{len(absent)} frontal image path(s) do not exist. Examples: {preview}")

    for value in df["chexbert_labels_binary"].tolist():
        normalize_label_dict(value)


def canonical_columns() -> list[str]:
    return REQUIRED_CANONICAL_COLUMNS + OPTIONAL_CANONICAL_COLUMNS


def missing_columns(df: pd.DataFrame, columns: Iterable[str]) -> list[str]:
    return [col for col in columns if col not in df.columns]
