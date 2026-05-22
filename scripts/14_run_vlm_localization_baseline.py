#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""Pure VLM localization/bbox baseline.

Image only + fixed localization prompt로 VLM의 순수 병변 탐지/bbox 능력을 측정한다.
TextGrad와 candidate prompt는 전혀 사용하지 않는다.

Outputs:
- vlm_bbox_predictions.csv
- vlm_lesion_scores.csv
- vlm_14label_metrics.json
- vlm_bbox_audit.html (optional)
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from vision_rag_cxr.data.labeler_chexbert import CHEXBERT_LABELS
from vision_rag_cxr.models.medgemma_generator import MedGemmaGenerator
from vision_rag_cxr.utils.io import ensure_dir, load_yaml

# Reuse the prompt/eval helpers from the preservation pilot script.
HELPER_PATH = REPO_ROOT / "scripts" / "12_sample_prompt_preservation_ttest.py"
spec = importlib.util.spec_from_file_location("prompt_preservation_helpers", HELPER_PATH)
helpers = importlib.util.module_from_spec(spec)
assert spec.loader is not None
spec.loader.exec_module(helpers)

ABNORMAL_LABELS = [label for label in CHEXBERT_LABELS if label != "No Finding"]


def _positive_labels_from_vec(vec: np.ndarray) -> list[str]:
    return [label for label, flag in zip(CHEXBERT_LABELS, vec) if int(flag) == 1]


def _write_baseline_html(rows: list[dict], out_path: Path) -> None:
    cards = []
    for row in rows:
        frontal_uri, fw, fh = helpers._image_data_uri(row["frontal_path"])
        lateral_uri, lw, lh = helpers._image_data_uri(row["lateral_path"])
        pred = json.loads(row["prediction_json"])
        gt_pos = ", ".join(json.loads(row["gt_positive_labels_json"]))
        pred_pos = ", ".join(json.loads(row["pred_positive_labels_json"]))
        cards.append(f"""
<section class="card">
  <h2>UID {row['uid']}</h2>
  <div class="meta"><b>GT labels:</b> {gt_pos}<br><b>Predicted labels:</b> {pred_pos}</div>
  <div class="meta"><b>Impression:</b> {row.get('gt_impression','')}</div>
  <div class="meta"><b>MeSH / Problems:</b> {row.get('mesh','')} / {row.get('problems','')}</div>
  <div class="grid">
    <div><h3>Frontal</h3><div class="imgwrap"><img src="{frontal_uri}">{helpers._boxes_for_html(pred, fw, fh)}</div></div>
    <div><h3>Lateral</h3><div class="imgwrap"><img src="{lateral_uri}">{helpers._boxes_for_html(pred, lw, lh)}</div></div>
  </div>
  <div class="review">
    <label><input type="checkbox"> bbox correct</label>
    <label><input type="checkbox"> lesion label correct</label>
    <label><input type="checkbox"> anatomy correct</label>
    <label><input type="checkbox"> missed lesion</label>
    <label><input type="checkbox"> hallucination</label>
    <textarea placeholder="review note"></textarea>
  </div>
</section>
""")
    html = """<!doctype html>
<html><head><meta charset="utf-8"><title>Pure VLM BBox Audit</title>
<style>
body{font-family:Arial,sans-serif;margin:24px;background:#f6f7f9;color:#20242a}.card{background:white;border:1px solid #d9dee7;border-radius:8px;padding:16px;margin:0 0 20px}.grid{display:grid;grid-template-columns:repeat(2,minmax(280px,1fr));gap:16px}.imgwrap{position:relative;border:1px solid #cbd2dd;background:#111}.imgwrap img{display:block;width:100%;height:auto}.box{position:absolute;border:3px solid #ff3b30;box-sizing:border-box}.box span{background:#ff3b30;color:white;font-size:12px;padding:2px 4px}.meta{font-size:14px;margin:8px 0}.review{display:flex;gap:12px;align-items:center;flex-wrap:wrap;margin-top:12px}.review textarea{width:100%;height:56px}@media(max-width:900px){.grid{grid-template-columns:1fr}}
</style></head><body>
<h1>Pure VLM Lesion/BBox Baseline Audit</h1>
<p>자동 metric은 CheXbert 14-label/proxy score입니다. bbox 정답성은 사람이 overlay를 보고 확인해야 합니다.</p>
""" + "\n".join(cards) + "\n</body></html>"
    out_path.write_text(html, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_csv", default="outputs/production/preprocessed/indiana_paired_samples_chexbert.csv")
    parser.add_argument("--split_csv", default="outputs/production/splits/split_seed_0.csv")
    parser.add_argument("--generator_config", default="configs/models/medgemma_real.yaml")
    parser.add_argument("--out_dir", default="outputs/vlm_localization_baseline")
    parser.add_argument("--sample_size", type=int, default=8)
    parser.add_argument("--use_all_inference", action="store_true")
    parser.add_argument("--abnormal_fraction", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--num_shards", type=int, default=1)
    parser.add_argument("--shard_index", type=int, default=0)
    parser.add_argument("--max_new_tokens", type=int, default=256)
    parser.add_argument("--skip_html", action="store_true")
    parser.add_argument("--max_html_items", type=int, default=120)
    args = parser.parse_args()

    out_dir = ensure_dir(args.out_dir)
    if args.split_csv and Path(args.split_csv).exists():
        df = pd.read_csv(args.split_csv)
        df = df[df["split"] == "inference"].reset_index(drop=True)
    else:
        df = pd.read_csv(args.data_csv)

    if args.use_all_inference:
        sample = df.sample(frac=1.0, random_state=args.seed).reset_index(drop=True)
        selection_mode = "all_inference"
    else:
        sample = helpers._select_sample(df, args.sample_size, args.abnormal_fraction, args.seed)
        selection_mode = "stratified_sample"

    if args.num_shards < 1:
        raise ValueError("num_shards must be >= 1")
    if args.shard_index < 0 or args.shard_index >= args.num_shards:
        raise ValueError(f"shard_index must be in [0, {args.num_shards - 1}], got {args.shard_index}")
    total_before_shard = len(sample)
    if args.num_shards > 1:
        sample = sample.iloc[args.shard_index::args.num_shards].reset_index(drop=True)
        selection_mode = f"{selection_mode}_shard_{args.shard_index}_of_{args.num_shards}"

    sample.to_csv(Path(out_dir) / "sampled_uids.csv", index=False)
    print(f"selection_mode={selection_mode}, n={len(sample)}, total_before_shard={total_before_shard}", flush=True)

    cfg = load_yaml(args.generator_config)
    cfg["include_context_images"] = False
    cfg["max_new_tokens"] = args.max_new_tokens
    cfg["temperature"] = 0.0
    visible_gpus = [x.strip() for x in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",") if x.strip()]
    if len(visible_gpus) == 1:
        cfg.pop("max_memory", None)
        cfg["device_map"] = "auto"

    generator = MedGemmaGenerator(cfg)
    prompt = helpers._make_prompt(helpers.BASE_STYLE)

    pred_rows = []
    score_rows = []
    y_true_all = []
    y_pred_all = []

    for i, (_, row) in enumerate(sample.iterrows(), start=1):
        print(f"[{i}/{len(sample)}] uid={row['uid']} pure_vlm_localization", flush=True)
        sample_dict = row.to_dict()
        pred = generator.generate_localization(sample_dict, prompt, context_examples=[])

        y_true_14 = helpers._gt_vector(row, CHEXBERT_LABELS)
        y_pred_14 = helpers._pred_vector(pred, CHEXBERT_LABELS)
        y_true_abn = helpers._gt_vector(row, ABNORMAL_LABELS)
        y_pred_abn = helpers._pred_vector(pred, ABNORMAL_LABELS)
        y_true_all.append(y_true_14)
        y_pred_all.append(y_pred_14)

        gt_labels = _positive_labels_from_vec(y_true_14)
        pred_labels = _positive_labels_from_vec(y_pred_14)
        pred_rows.append({
            "uid": row["uid"],
            "frontal_path": row.get("frontal_path", ""),
            "lateral_path": row.get("lateral_path", ""),
            "gt_impression": row.get("impression", ""),
            "mesh": row.get("mesh", row.get("MeSH", "")),
            "problems": row.get("problems", row.get("Problems", "")),
            "gt_positive_labels_json": json.dumps(gt_labels, ensure_ascii=False),
            "pred_positive_labels_json": json.dumps(pred_labels, ensure_ascii=False),
            "prediction_json": json.dumps(pred, ensure_ascii=False),
        })
        score_rows.append({
            "uid": row["uid"],
            "abnormal_f1": helpers._sample_f1(y_true_abn, y_pred_abn),
            "abnormal_precision": helpers._sample_precision(y_true_abn, y_pred_abn),
            "abnormal_recall": helpers._sample_recall(y_true_abn, y_pred_abn),
            "bbox_validity": helpers._bbox_validity(pred),
            "anatomy_proxy": helpers._anatomy_score(row, pred),
        })

    pred_df = pd.DataFrame(pred_rows)
    score_df = pd.DataFrame(score_rows)
    pred_df.to_csv(Path(out_dir) / "vlm_bbox_predictions.csv", index=False)
    score_df.to_csv(Path(out_dir) / "vlm_lesion_scores.csv", index=False)

    y_true = np.vstack(y_true_all)
    y_pred = np.vstack(y_pred_all)
    summary = {
        "n": int(len(score_df)),
        "selection_mode": selection_mode,
        "total_before_shard": int(total_before_shard),
        "num_shards": int(args.num_shards),
        "shard_index": int(args.shard_index),
        "metric_note": "Pure VLM image-only localization. BBox IoU is not computed because IU has no official bbox GT.",
        "lesion_score": "per-sample abnormal-label F1 excluding No Finding",
        "mean_abnormal_f1": float(score_df["abnormal_f1"].mean()) if len(score_df) else None,
        "mean_bbox_validity": float(score_df["bbox_validity"].mean()) if len(score_df) else None,
        "mean_anatomy_proxy": float(score_df["anatomy_proxy"].mean()) if len(score_df) else None,
        "chexbert_14label_metrics": helpers._aggregate_metrics(y_true, y_pred),
    }
    (Path(out_dir) / "vlm_14label_metrics.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    if not args.skip_html:
        _write_baseline_html(pred_rows[:args.max_html_items], Path(out_dir) / "vlm_bbox_audit.html")

    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)
    print(f"saved: {out_dir}", flush=True)


if __name__ == "__main__":
    main()
