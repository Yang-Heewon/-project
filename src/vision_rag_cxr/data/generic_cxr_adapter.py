"""Generic CSV-to-canonical adapter for plug-and-play CXR datasets."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from vision_rag_cxr.data.canonical_schema import normalize_label_dict, validate_canonical_samples
from vision_rag_cxr.data.label_mapper_mesh_problem import map_mesh_problems_to_labels
from vision_rag_cxr.data.labeler_chexbert import CHEXBERT_LABELS, CheXbertLikeLabeler
from vision_rag_cxr.utils.io import ensure_dir, save_jsonl


def _safe_text(value: Any) -> str:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return ""
    return str(value)


def _mapped(row: pd.Series, mapping: dict, name: str, default: str = "") -> str:
    col = mapping.get(name)
    if not col:
        return default
    if col not in row:
        raise ValueError(f"column_mapping.{name} points to missing column: {col}")
    return _safe_text(row[col])


def _resolve_path(path: str, image_root: Path | None) -> str:
    text = str(path or "").strip()
    if not text:
        return ""
    p = Path(text)
    if p.is_absolute() or image_root is None:
        return str(p)
    return str((image_root / p).resolve())


def _label_from_columns(row: pd.Series, label_columns: dict | None) -> dict[str, int] | None:
    if not label_columns:
        return None
    out = {}
    for label in CHEXBERT_LABELS:
        col = label_columns.get(label)
        if not col:
            out[label] = 0
            continue
        if col not in row:
            raise ValueError(f"label_columns.{label} points to missing column: {col}")
        value = row[col]
        if isinstance(value, str):
            out[label] = 1 if value.strip().lower() in {"1", "true", "yes", "positive", "pos"} else 0
        else:
            out[label] = int(float(value)) if not pd.isna(value) else 0
    return out


def _label_text(row: pd.Series, mapping: dict, config: dict) -> str:
    source = str(config.get("label_text_source", "findings_plus_impression")).lower()
    findings = _mapped(row, mapping, "findings")
    impression = _mapped(row, mapping, "impression")
    report_text = _mapped(row, mapping, "report_text")
    if source == "impression":
        return impression or report_text or findings
    if source == "findings":
        return findings or report_text or impression
    if source == "report_text":
        return report_text or " ".join(x for x in [findings, impression] if x)
    return " ".join(x for x in [findings, impression] if x) or report_text


def prepare_generic_cxr_dataset(config: dict) -> pd.DataFrame:
    """Convert an arbitrary CXR CSV into the canonical pipeline schema.

    Required config keys:
    - ``source_csv``
    - ``column_mapping.uid``
    - ``column_mapping.frontal_path``

    Labels can come from an existing JSON column, per-label columns, or the
    configured CheXbert-like labeler.
    """
    source_csv = Path(config["source_csv"])
    if not source_csv.exists():
        raise FileNotFoundError(f"source_csv not found: {source_csv}")

    mapping = dict(config.get("column_mapping", {}))
    if not mapping.get("uid") or not mapping.get("frontal_path"):
        raise ValueError("column_mapping.uid and column_mapping.frontal_path are required.")

    image_root = Path(config["image_root"]).resolve() if config.get("image_root") else None
    df = pd.read_csv(source_csv)
    labeler = CheXbertLikeLabeler(
        backend=config.get("labeler_backend", "keyword_fallback"),
        checkpoint_path=config.get("chexbert_checkpoint_path"),
        uncertain_policy=config.get("uncertain_policy", "u_one"),
    )

    label_texts = [_label_text(row, mapping, config) for _, row in df.iterrows()]
    generated_labels = labeler.label_texts(label_texts)
    label_json_col = mapping.get("chexbert_labels_binary")
    label_columns = config.get("label_columns")

    rows = []
    for pos, (_, row) in enumerate(df.iterrows()):
        uid = _mapped(row, mapping, "uid").strip()
        frontal_path = _resolve_path(_mapped(row, mapping, "frontal_path"), image_root)
        lateral_path = _resolve_path(_mapped(row, mapping, "lateral_path"), image_root)
        findings = _mapped(row, mapping, "findings")
        impression = _mapped(row, mapping, "impression") or _mapped(row, mapping, "report_text")
        mesh = _mapped(row, mapping, "mesh")
        problems = _mapped(row, mapping, "problems")

        if label_json_col:
            labels = normalize_label_dict(row[label_json_col])
        else:
            labels = _label_from_columns(row, label_columns) or generated_labels[pos]

        all_paths = [p for p in [frontal_path, lateral_path] if p]
        aux_labels = map_mesh_problems_to_labels(mesh, problems)
        record = {
            "uid": uid,
            "frontal_path": frontal_path,
            "lateral_path": lateral_path,
            "num_images_for_uid": len(all_paths),
            "all_image_paths": json.dumps(all_paths, ensure_ascii=False),
            "image_description": _mapped(row, mapping, "image_description"),
            "indication": _mapped(row, mapping, "indication"),
            "comparison": _mapped(row, mapping, "comparison"),
            "findings": findings,
            "impression": impression,
            "mesh": mesh,
            "problems": problems,
            "MeSH": mesh,
            "Problems": problems,
            "label_text_used": label_texts[pos],
            "primary_label_source": config.get("label_text_source", "findings_plus_impression"),
            "secondary_label_source": "",
            "auxiliary_audit_source": "mesh_plus_problems",
            "label_space": "CheXpert/CheXbert 14 labels",
            "uncertain_policy": config.get("uncertain_policy", "u_one"),
            "chexbert_labels_binary": json.dumps(labels, ensure_ascii=False),
            "chexbert_labels_raw": json.dumps(labels, ensure_ascii=False),
            "mesh_problem_labels": json.dumps(aux_labels, ensure_ascii=False),
            "anatomy_pathology_phrase": " | ".join(
                x for x in [mesh, problems, impression[:300], findings[:300]] if str(x).strip()
            ),
        }
        rows.append(record)

    out = pd.DataFrame(rows).drop_duplicates(subset=["uid"]).reset_index(drop=True)
    validate_canonical_samples(out, require_image_paths=bool(config.get("require_image_paths", True)))

    out_dir = ensure_dir(config.get("output_dir", "outputs/generic_cxr/preprocessed"))
    csv_path = out_dir / "canonical_samples.csv"
    jsonl_path = out_dir / "canonical_samples.jsonl"
    out.to_csv(csv_path, index=False)
    # Compatibility alias for older scripts that used the Indiana name.
    out.to_csv(out_dir / "indiana_paired_samples.csv", index=False)
    save_jsonl(out.to_dict(orient="records"), jsonl_path)

    summary = {
        "source_csv": str(source_csv),
        "image_root": str(image_root) if image_root else None,
        "rows": int(len(out)),
        "output_csv": str(csv_path),
        "labeler_backend": config.get("labeler_backend", "keyword_fallback"),
    }
    (out_dir / "prepare_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return out
