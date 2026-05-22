#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""Merge pure VLM localization baseline shards."""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from vision_rag_cxr.data.labeler_chexbert import CHEXBERT_LABELS

HELPER_PATH = REPO_ROOT / "scripts" / "12_sample_prompt_preservation_ttest.py"
spec = importlib.util.spec_from_file_location("prompt_preservation_helpers", HELPER_PATH)
helpers = importlib.util.module_from_spec(spec)
assert spec.loader is not None
spec.loader.exec_module(helpers)


def _vec(labels_json: str) -> np.ndarray:
    labels = set(json.loads(labels_json) if isinstance(labels_json, str) else labels_json)
    return np.asarray([int(label in labels) for label in CHEXBERT_LABELS], dtype=int)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--shards_dir", required=True)
    parser.add_argument("--out_dir", required=True)
    args = parser.parse_args()

    shards_dir = Path(args.shards_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    pred_files = sorted(shards_dir.glob("shard_*/vlm_bbox_predictions.csv"))
    score_files = sorted(shards_dir.glob("shard_*/vlm_lesion_scores.csv"))
    if not pred_files or not score_files:
        raise FileNotFoundError(f"No shard CSVs found under {shards_dir}")

    pred = pd.concat([pd.read_csv(path) for path in pred_files], ignore_index=True)
    scores = pd.concat([pd.read_csv(path) for path in score_files], ignore_index=True)
    pred = pred.drop_duplicates("uid").sort_values("uid").reset_index(drop=True)
    scores = scores.drop_duplicates("uid").sort_values("uid").reset_index(drop=True)

    pred.to_csv(out_dir / "vlm_bbox_predictions.csv", index=False)
    scores.to_csv(out_dir / "vlm_lesion_scores.csv", index=False)

    y_true = np.vstack([_vec(x) for x in pred["gt_positive_labels_json"]])
    y_pred = np.vstack([_vec(x) for x in pred["pred_positive_labels_json"]])
    summary = {
        "n": int(len(scores)),
        "num_prediction_shards": len(pred_files),
        "num_score_shards": len(score_files),
        "metric_note": "Pure VLM image-only localization. BBox IoU is not computed because IU has no official bbox GT.",
        "lesion_score": "per-sample abnormal-label F1 excluding No Finding",
        "mean_abnormal_f1": float(scores["abnormal_f1"].mean()) if len(scores) else None,
        "mean_bbox_validity": float(scores["bbox_validity"].mean()) if len(scores) else None,
        "mean_anatomy_proxy": float(scores["anatomy_proxy"].mean()) if len(scores) else None,
        "chexbert_14label_metrics": helpers._aggregate_metrics(y_true, y_pred),
    }
    (out_dir / "vlm_14label_metrics.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)
    print(f"saved: {out_dir}", flush=True)


if __name__ == "__main__":
    main()
