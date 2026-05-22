#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""Merge prompt-preservation shard outputs.

각 GPU shard가 만든 sample_predictions.csv / sample_lesion_scores.csv를 합치고,
전체 paired t-test / non-inferiority gate를 다시 계산한다.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from vision_rag_cxr.data.labeler_chexbert import CHEXBERT_LABELS
from vision_rag_cxr.prompting.textgrad_optimizer import evaluate_lesion_preservation_ttest


def _vec(labels_json: str) -> np.ndarray:
    labels = set(json.loads(labels_json) if isinstance(labels_json, str) else labels_json)
    return np.asarray([int(label in labels) for label in CHEXBERT_LABELS], dtype=int)


def _aggregate_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    tp = ((y_true == 1) & (y_pred == 1)).sum(axis=0).astype(float)
    fp = ((y_true == 0) & (y_pred == 1)).sum(axis=0).astype(float)
    fn = ((y_true == 1) & (y_pred == 0)).sum(axis=0).astype(float)
    precision_per = np.divide(tp, tp + fp, out=np.zeros_like(tp), where=(tp + fp) > 0)
    recall_per = np.divide(tp, tp + fn, out=np.zeros_like(tp), where=(tp + fn) > 0)
    f1_per = np.divide(2 * precision_per * recall_per, precision_per + recall_per, out=np.zeros_like(tp), where=(precision_per + recall_per) > 0)
    tp_micro = float(tp.sum())
    fp_micro = float(fp.sum())
    fn_micro = float(fn.sum())
    p_micro = tp_micro / (tp_micro + fp_micro) if tp_micro + fp_micro else 0.0
    r_micro = tp_micro / (tp_micro + fn_micro) if tp_micro + fn_micro else 0.0
    f1_micro = 2 * p_micro * r_micro / (p_micro + r_micro) if p_micro + r_micro else 0.0
    return {
        "micro_precision": float(p_micro),
        "micro_recall": float(r_micro),
        "micro_f1": float(f1_micro),
        "macro_precision": float(np.mean(precision_per)),
        "macro_recall": float(np.mean(recall_per)),
        "macro_f1": float(np.mean(f1_per)),
        "subset_accuracy": float(np.mean(np.all(y_true == y_pred, axis=1))),
        "labelwise_accuracy": float(np.mean(y_true == y_pred)),
        "hamming_loss": float(np.mean(y_true != y_pred)),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--shards_dir", required=True)
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--margin", type=float, default=0.05)
    parser.add_argument("--alpha", type=float, default=0.05)
    args = parser.parse_args()

    shards_dir = Path(args.shards_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    pred_files = sorted(shards_dir.glob("shard_*/sample_predictions.csv"))
    score_files = sorted(shards_dir.glob("shard_*/sample_lesion_scores.csv"))
    if not pred_files or not score_files:
        raise FileNotFoundError(f"No shard CSVs found under {shards_dir}")

    pred = pd.concat([pd.read_csv(path) for path in pred_files], ignore_index=True)
    scores = pd.concat([pd.read_csv(path) for path in score_files], ignore_index=True)
    pred = pred.drop_duplicates("uid").sort_values("uid").reset_index(drop=True)
    scores = scores.drop_duplicates("uid").sort_values("uid").reset_index(drop=True)

    pred.to_csv(out_dir / "sample_predictions.csv", index=False)
    scores.to_csv(out_dir / "sample_lesion_scores.csv", index=False)

    y_true = np.vstack([_vec(x) for x in pred["gt_positive_labels_json"]])
    y_base = np.vstack([_vec(x) for x in pred["baseline_positive_labels_json"]])
    y_cand = np.vstack([_vec(x) for x in pred["candidate_positive_labels_json"]])

    gate = evaluate_lesion_preservation_ttest(
        scores["baseline_abnormal_f1"].astype(float).to_list(),
        scores["candidate_abnormal_f1"].astype(float).to_list(),
        margin=args.margin,
        alpha=args.alpha,
        mode="noninferiority",
        min_samples=len(scores),
    )
    summary = {
        "n": int(len(scores)),
        "num_prediction_shards": len(pred_files),
        "num_score_shards": len(score_files),
        "lesion_score_for_ttest": "per-sample abnormal-label F1 excluding No Finding",
        "baseline_14label_metrics": _aggregate_metrics(y_true, y_base),
        "candidate_14label_metrics": _aggregate_metrics(y_true, y_cand),
        "lesion_preservation_gate": gate,
    }
    (out_dir / "sample_metric_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)
    print(f"saved: {out_dir}", flush=True)


if __name__ == "__main__":
    main()
