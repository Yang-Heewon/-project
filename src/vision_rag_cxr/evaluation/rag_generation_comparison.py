"""Compare paired No-RAG and RAG generation predictions."""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from vision_rag_cxr.data.labeler_chexbert import CHEXBERT_LABELS, CheXbertLikeLabeler
from vision_rag_cxr.prompting.parser import parse_json_output
from vision_rag_cxr.utils.io import ensure_dir


ABNORMAL_LABELS = [label for label in CHEXBERT_LABELS if label != "No Finding"]


def _json_loads(value: Any) -> Any:
    if isinstance(value, (dict, list)):
        return value
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return None
    text = str(value).strip()
    if not text:
        return None
    try:
        return json.loads(text)
    except Exception:
        return None


def _strip_fence(text: Any) -> str:
    value = "" if text is None or (isinstance(text, float) and pd.isna(text)) else str(text).strip()
    value = re.sub(r"^```(?:json)?\s*", "", value, flags=re.IGNORECASE)
    value = re.sub(r"\s*```$", "", value)
    return value.strip()


def _prediction_text(row: pd.Series) -> str:
    parsed = _json_loads(row.get("parsed_output"))
    if not isinstance(parsed, dict):
        parsed, _ = parse_json_output(_strip_fence(row.get("raw_output")))
    if isinstance(parsed, dict):
        chunks = []
        for key in ["impression", "global_impression_optional", "raw_text"]:
            if parsed.get(key):
                chunks.append(str(parsed[key]))
        for key in ["mentioned_findings", "findings", "uncertainty_phrases"]:
            value = parsed.get(key)
            if isinstance(value, list):
                chunks.extend(str(x) for x in value)
            elif value:
                chunks.append(str(value))
        return " ".join(chunks).strip()
    return _strip_fence(row.get("raw_output"))


def _label_vector_from_json(value: Any) -> np.ndarray:
    parsed = _json_loads(value) or {}
    return np.asarray([int(parsed.get(label, 0)) for label in CHEXBERT_LABELS], dtype=int)


def _label_vector_from_text(labeler: CheXbertLikeLabeler, text: str) -> np.ndarray:
    labels = labeler.label_texts([text])[0]
    return np.asarray([int(labels.get(label, 0)) for label in CHEXBERT_LABELS], dtype=int)


def _aggregate(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    tp = ((y_true == 1) & (y_pred == 1)).sum(axis=0).astype(float)
    fp = ((y_true == 0) & (y_pred == 1)).sum(axis=0).astype(float)
    fn = ((y_true == 1) & (y_pred == 0)).sum(axis=0).astype(float)
    precision = np.divide(tp, tp + fp, out=np.zeros_like(tp), where=(tp + fp) > 0)
    recall = np.divide(tp, tp + fn, out=np.zeros_like(tp), where=(tp + fn) > 0)
    f1 = np.divide(2 * precision * recall, precision + recall, out=np.zeros_like(tp), where=(precision + recall) > 0)
    tp_micro, fp_micro, fn_micro = float(tp.sum()), float(fp.sum()), float(fn.sum())
    micro_p = tp_micro / (tp_micro + fp_micro) if tp_micro + fp_micro else 0.0
    micro_r = tp_micro / (tp_micro + fn_micro) if tp_micro + fn_micro else 0.0
    micro_f1 = 2 * micro_p * micro_r / (micro_p + micro_r) if micro_p + micro_r else 0.0
    return {
        "micro_precision": float(micro_p),
        "micro_recall": float(micro_r),
        "micro_f1": float(micro_f1),
        "macro_precision": float(np.mean(precision)),
        "macro_recall": float(np.mean(recall)),
        "macro_f1": float(np.mean(f1)),
        "subset_accuracy": float(np.mean(np.all(y_true == y_pred, axis=1))),
        "labelwise_accuracy": float(np.mean(y_true == y_pred)),
        "hamming_loss": float(np.mean(y_true != y_pred)),
    }


def _abnormal_f1(gt: np.ndarray, pred: np.ndarray) -> float:
    idx = [CHEXBERT_LABELS.index(label) for label in ABNORMAL_LABELS]
    y_true = gt[idx]
    y_pred = pred[idx]
    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())
    if tp == fp == fn == 0:
        return 1.0
    return float(2 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) else 0.0


def _positive_labels(vec: np.ndarray) -> str:
    return "|".join(label for label, value in zip(CHEXBERT_LABELS, vec) if int(value) == 1)


def compare_rag_generation(config: dict[str, Any]) -> dict[str, Path]:
    """Write condition-level and paired comparison metrics for final predictions."""
    predictions_path = Path(config["predictions_path"])
    output_dir = ensure_dir(config.get("output_dir", predictions_path.parent / "comparison"))
    labeler = CheXbertLikeLabeler(
        backend=config.get("labeler_backend", "keyword_fallback"),
        uncertain_policy=config.get("uncertain_policy", "u_one"),
    )

    df = pd.read_csv(predictions_path)
    if "condition" not in df.columns:
        raise ValueError("predictions.csv must contain a condition column with no_rag/vision_rag.")

    sample_rows = []
    metric_rows = []
    for condition, group in df.groupby("condition", sort=True):
        y_true = []
        y_pred = []
        abnormal_scores = []
        for _, row in group.iterrows():
            gt = _label_vector_from_json(row.get("gt_labels"))
            text = _prediction_text(row)
            pred = _label_vector_from_text(labeler, text)
            y_true.append(gt)
            y_pred.append(pred)
            abnormal = _abnormal_f1(gt, pred)
            abnormal_scores.append(abnormal)
            sample_rows.append(
                {
                    "uid": row.get("uid"),
                    "condition": condition,
                    "prediction_text": text,
                    "gt_positive_labels": _positive_labels(gt),
                    "pred_positive_labels": _positive_labels(pred),
                    "abnormal_f1": abnormal,
                    "retrieved_k": len(_json_loads(row.get("retrieved_uids")) or []),
                }
            )
        metrics = _aggregate(np.asarray(y_true, dtype=int), np.asarray(y_pred, dtype=int))
        metrics.update(
            {
                "condition": condition,
                "rows": int(len(group)),
                "unique_uids": int(group["uid"].nunique()) if "uid" in group.columns else int(len(group)),
                "mean_abnormal_f1": float(np.mean(abnormal_scores)) if abnormal_scores else 0.0,
                "mean_retrieved_k": float(np.mean([r["retrieved_k"] for r in sample_rows if r["condition"] == condition])),
            }
        )
        metric_rows.append(metrics)

    per_sample = pd.DataFrame(sample_rows)
    metrics_df = pd.DataFrame(metric_rows)

    paired_delta = pd.DataFrame()
    if {"no_rag", "vision_rag"}.issubset(set(per_sample["condition"])):
        wide = per_sample.pivot(index="uid", columns="condition", values="abnormal_f1").reset_index()
        wide["delta_vision_rag_minus_no_rag"] = wide["vision_rag"] - wide["no_rag"]
        paired_delta = wide

    paired_summary = {
        "n_pairs": int(len(paired_delta)),
        "mean_delta_abnormal_f1": float(paired_delta["delta_vision_rag_minus_no_rag"].mean()) if len(paired_delta) else None,
        "median_delta_abnormal_f1": float(paired_delta["delta_vision_rag_minus_no_rag"].median()) if len(paired_delta) else None,
        "improved_count": int((paired_delta["delta_vision_rag_minus_no_rag"] > 0).sum()) if len(paired_delta) else 0,
        "same_count": int((paired_delta["delta_vision_rag_minus_no_rag"] == 0).sum()) if len(paired_delta) else 0,
        "worse_count": int((paired_delta["delta_vision_rag_minus_no_rag"] < 0).sum()) if len(paired_delta) else 0,
    }

    metrics_path = output_dir / "metrics_by_condition.csv"
    per_sample_path = output_dir / "per_sample_scores.csv"
    paired_delta_path = output_dir / "paired_delta.csv"
    summary_path = output_dir / "comparison_summary.json"
    metrics_df.to_csv(metrics_path, index=False)
    per_sample.to_csv(per_sample_path, index=False)
    paired_delta.to_csv(paired_delta_path, index=False)
    summary_path.write_text(
        json.dumps(
            {
                "predictions_path": str(predictions_path),
                "output_dir": str(output_dir),
                "paired_summary": paired_summary,
                "metrics": metric_rows,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    return {
        "metrics_by_condition": metrics_path,
        "per_sample_scores": per_sample_path,
        "paired_delta": paired_delta_path,
        "comparison_summary": summary_path,
    }
