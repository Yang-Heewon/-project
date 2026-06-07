#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""Evaluate rough bbox-to-report grounding without official bbox GT.

This is not IoU. It checks whether the VLM's lesion bbox and lesion text are
roughly consistent with GT MeSH/Problems/findings/impression location cues.
"""

from __future__ import annotations

import argparse
import html
import json
import math
import re
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from vision_rag_cxr.data.labeler_chexbert import CHEXBERT_LABELS
from vision_rag_cxr.prompting.parser import parse_json_output

ABNORMAL_LABELS = [label for label in CHEXBERT_LABELS if label != "No Finding"]

LOCALIZATION_EXPERIMENTS = [
    "image_only_localization",
    "unrelated_rag_localization",
    "related_rag_localization",
]

LABEL_SYNONYMS = {
    "Enlarged Cardiomediastinum": ["enlarged cardiomediastinum", "wide mediastinum", "mediastinal widening"],
    "Cardiomegaly": ["cardiomegaly", "enlarged heart", "cardiac enlargement", "heart size"],
    "Lung Lesion": ["lung lesion", "nodule", "mass", "pulmonary nodule", "pulmonary mass"],
    "Lung Opacity": ["lung opacity", "opacity", "opacification", "infiltrate", "airspace opacity"],
    "Edema": ["edema", "pulmonary edema", "vascular congestion"],
    "Consolidation": ["consolidation", "consolidative"],
    "Pneumonia": ["pneumonia", "infectious infiltrate"],
    "Atelectasis": ["atelectasis", "atelectatic", "volume loss"],
    "Pneumothorax": ["pneumothorax", "ptx"],
    "Pleural Effusion": ["pleural effusion", "effusion", "costophrenic blunting"],
    "Pleural Other": ["pleural thickening", "pleural scarring", "pleural plaque"],
    "Fracture": ["fracture", "rib fracture", "clavicle fracture"],
    "Support Devices": ["support device", "tube", "catheter", "line", "pacemaker", "sternotomy", "port", "device"],
}

SIDE_TERMS = {
    "left": ["left"],
    "right": ["right"],
    "bilateral": ["bilateral", "both", "diffuse"],
}

VERTICAL_TERMS = {
    "upper": ["upper", "apical", "apex"],
    "mid": ["middle", "mid", "hilar", "perihilar"],
    "lower": ["lower", "basal", "base", "basilar", "costophrenic", "retrocardiac"],
}

ANATOMY_TERMS = {
    "lung": ["lung", "pulmonary"],
    "pleural": ["pleural", "costophrenic"],
    "cardiomediastinal": ["cardiomediastinal", "heart", "cardiac", "mediastinum"],
    "rib": ["rib", "clavicle", "osseous"],
    "diaphragm": ["diaphragm", "hemidiaphragm"],
}


def esc(value: Any) -> str:
    return html.escape("" if value is None or (isinstance(value, float) and pd.isna(value)) else str(value), quote=True)


def json_loads(value: Any) -> Any:
    if isinstance(value, (dict, list)):
        return value
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return None
    try:
        return json.loads(str(value))
    except Exception:
        return None


def parse_prediction(value: Any) -> dict:
    parsed, _ = parse_json_output(str(value))
    return parsed if isinstance(parsed, dict) else {"raw_text": str(value)}


def gt_text(row: pd.Series) -> str:
    parts = [
        row.get("mesh", ""),
        row.get("problems", ""),
        row.get("MeSH", ""),
        row.get("Problems", ""),
        row.get("findings", ""),
        row.get("impression", ""),
        row.get("anatomy_pathology_phrase", ""),
    ]
    return " ".join("" if pd.isna(x) else str(x) for x in parts).lower()


def extract_terms(text: str, term_map: dict[str, list[str]]) -> set[str]:
    found = set()
    for key, terms in term_map.items():
        if any(re.search(rf"\b{re.escape(term)}\b", text) for term in terms):
            found.add(key)
    return found


def gt_labels(row: pd.Series) -> set[str]:
    parsed = json_loads(row.get("chexbert_labels_binary")) or json_loads(row.get("gt_labels")) or {}
    return {label for label in CHEXBERT_LABELS if int(parsed.get(label, 0)) == 1}


def label_from_lesion(lesion: dict) -> set[str]:
    text = " ".join(str(lesion.get(k, "")) for k in ["label", "anatomy", "evidence"]).lower()
    labels = set()
    for label, terms in LABEL_SYNONYMS.items():
        if label.lower() in text or any(term in text for term in terms):
            labels.add(label)
    return labels


def bbox_norm(lesion: dict, image_path: str) -> tuple[float, float, float, float] | None:
    bbox = lesion.get("bbox_norm", lesion.get("bbox"))
    if not isinstance(bbox, list) or len(bbox) != 4:
        return None
    try:
        vals = [float(x) for x in bbox]
    except Exception:
        return None
    if vals[2] <= vals[0] or vals[3] <= vals[1]:
        return None
    if max(vals) <= 1.5:
        return tuple(vals)  # already normalized
    try:
        with Image.open(image_path) as im:
            w, h = im.size
        return vals[0] / w, vals[1] / h, vals[2] / w, vals[3] / h
    except Exception:
        # Fallback for legacy pixel-like outputs. Assume a 512 square canvas.
        return vals[0] / 512.0, vals[1] / 512.0, vals[2] / 512.0, vals[3] / 512.0


def bbox_region(bbox: tuple[float, float, float, float]) -> tuple[str, str]:
    x1, y1, x2, y2 = bbox
    cx = (x1 + x2) / 2.0
    cy = (y1 + y2) / 2.0
    # Frontal CXR convention: image-left roughly corresponds to patient-right.
    if cx < 0.45:
        side = "right"
    elif cx > 0.55:
        side = "left"
    else:
        side = "central"
    if cy < 0.33:
        vertical = "upper"
    elif cy > 0.66:
        vertical = "lower"
    else:
        vertical = "mid"
    return side, vertical


def side_match(pred_side: str, gt_sides: set[str]) -> float | None:
    if not gt_sides:
        return None
    if "bilateral" in gt_sides and pred_side in {"left", "right", "central"}:
        return 1.0
    if pred_side in gt_sides:
        return 1.0
    if pred_side == "central" and gt_sides.intersection({"left", "right"}):
        return 0.5
    return 0.0


def vertical_match(pred_vertical: str, gt_verticals: set[str]) -> float | None:
    if not gt_verticals:
        return None
    return 1.0 if pred_vertical in gt_verticals else 0.0


def best_grounding_for_row(row: pd.Series) -> dict[str, Any]:
    text = gt_text(row)
    gt_sides = extract_terms(text, SIDE_TERMS)
    gt_verticals = extract_terms(text, VERTICAL_TERMS)
    gt_anatomy = extract_terms(text, ANATOMY_TERMS)
    gt_active = gt_labels(row)
    gt_abnormal = gt_active.intersection(ABNORMAL_LABELS)
    pred = parse_prediction(row.get("raw_output", ""))
    lesions = pred.get("lesions", []) if isinstance(pred, dict) else []
    if not isinstance(lesions, list):
        lesions = []

    if not gt_abnormal:
        # For normal cases, correct behavior is no lesion bbox.
        return {
            "bbox_text_grounding_score": 1.0 if len(lesions) == 0 else 0.0,
            "best_pathology_match": 1.0 if len(lesions) == 0 else 0.0,
            "best_location_match": 1.0 if len(lesions) == 0 else 0.0,
            "bbox_validity": 1.0 if len(lesions) == 0 else 0.0,
            "num_pred_lesions": len(lesions),
            "gt_location_specific": 0,
            "best_pred_region": "",
            "gt_sides": "|".join(sorted(gt_sides)),
            "gt_verticals": "|".join(sorted(gt_verticals)),
            "gt_anatomy": "|".join(sorted(gt_anatomy)),
        }

    best = {
        "bbox_text_grounding_score": 0.0,
        "best_pathology_match": 0.0,
        "best_location_match": 0.0,
        "bbox_validity": 0.0,
        "best_pred_region": "",
    }
    for lesion in lesions:
        if not isinstance(lesion, dict):
            continue
        norm = bbox_norm(lesion, str(row.get("frontal_path", "")))
        if norm is None:
            bbox_ok = 0.0
            pred_side, pred_vertical = "", ""
        else:
            bbox_ok = 1.0
            pred_side, pred_vertical = bbox_region(norm)

        pred_labels = label_from_lesion(lesion)
        pathology = 1.0 if pred_labels.intersection(gt_abnormal) else 0.0

        sm = side_match(pred_side, gt_sides)
        vm = vertical_match(pred_vertical, gt_verticals)
        anatomy_text = str(lesion.get("anatomy", "")).lower()
        pred_anatomy = extract_terms(anatomy_text, ANATOMY_TERMS)
        am = 1.0 if pred_anatomy.intersection(gt_anatomy) else (None if not gt_anatomy else 0.0)

        available = [x for x in [sm, vm, am] if x is not None]
        location = float(np.mean(available)) if available else 0.5
        score = bbox_ok * pathology * location
        if score > best["bbox_text_grounding_score"]:
            best = {
                "bbox_text_grounding_score": score,
                "best_pathology_match": pathology,
                "best_location_match": location,
                "bbox_validity": bbox_ok,
                "best_pred_region": f"{pred_side}/{pred_vertical}",
            }

    best.update(
        {
            "num_pred_lesions": len(lesions),
            "gt_location_specific": int(bool(gt_sides or gt_verticals or gt_anatomy)),
            "gt_sides": "|".join(sorted(gt_sides)),
            "gt_verticals": "|".join(sorted(gt_verticals)),
            "gt_anatomy": "|".join(sorted(gt_anatomy)),
        }
    )
    return best


def make_plot(summary: pd.DataFrame, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(9, 5))
    values = summary["mean_bbox_text_grounding_score"].to_numpy()
    labels = summary["experiment"].str.replace("_", "\n").to_list()
    colors = ["#476A8F", "#9A6A3A", "#2F7D5A"]
    ax.bar(range(len(values)), values, color=colors[: len(values)])
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("Mean bbox-text grounding score")
    ax.set_title("Rough bbox location consistency with GT MeSH/Problems/Impression")
    ax.set_xticks(range(len(values)))
    ax.set_xticklabels(labels, fontsize=9)
    ax.grid(axis="y", alpha=0.25)
    for i, v in enumerate(values):
        ax.text(i, v + 0.02, f"{v:.3f}", ha="center", fontsize=10)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def make_html(summary: pd.DataFrame, examples: pd.DataFrame, out_path: Path) -> None:
    rows = summary.to_html(index=False, float_format=lambda x: f"{x:.4f}", classes="metrics")
    ex_rows = []
    for _, row in examples.head(60).iterrows():
        ex_rows.append(
            f"<tr><td>{esc(row['experiment'])}</td><td>{esc(row['uid'])}</td><td>{row['bbox_text_grounding_score']:.3f}</td>"
            f"<td>{esc(row['best_pred_region'])}</td><td>{esc(row['gt_sides'])}</td><td>{esc(row['gt_verticals'])}</td>"
            f"<td>{esc(row['gt_anatomy'])}</td><td>{esc(str(row.get('raw_output',''))[:420])}</td></tr>"
        )
    html_text = f"""<!doctype html>
<html lang="ko"><head><meta charset="utf-8"><title>BBox Text Grounding</title>
<style>
body {{ font-family:Arial, sans-serif; margin:0; background:#f6f8fb; color:#17202a; }}
header {{ background:white; padding:24px 30px; border-bottom:1px solid #d9e0ea; }}
main {{ padding:24px 30px; }}
.panel {{ background:white; border:1px solid #d9e0ea; border-radius:8px; padding:18px; margin-bottom:18px; }}
table {{ border-collapse:collapse; width:100%; font-size:13px; }}
th,td {{ border-bottom:1px solid #e5e7eb; padding:8px; vertical-align:top; }}
img {{ max-width:100%; border:1px solid #d9e0ea; border-radius:8px; }}
code {{ background:#eef2f7; padding:2px 5px; border-radius:4px; }}
</style></head><body>
<header><h1>BBox 위치-텍스트 grounding proxy 평가</h1>
<p>공식 bbox GT가 없는 Indiana에서 predicted bbox의 coarse 위치가 GT MeSH/Problems/findings/impression 단서와 맞는지 보는 proxy metric.</p></header>
<main>
<section class="panel"><h2>주의</h2><p>이 점수는 IoU가 아니다. bbox 좌표를 left/right/central 및 upper/mid/lower로 변환하고, predicted lesion label/anatomy가 GT text 단서와 맞는지 평가한다.</p></section>
<section class="panel"><h2>Summary</h2>{rows}</section>
<section class="panel"><h2>Plot</h2><img src="bbox_text_grounding_bar.png"></section>
<section class="panel"><h2>Examples</h2><table><thead><tr><th>Experiment</th><th>UID</th><th>Score</th><th>Pred region</th><th>GT side</th><th>GT vertical</th><th>GT anatomy</th><th>Raw output</th></tr></thead><tbody>{''.join(ex_rows)}</tbody></table></section>
</main></body></html>"""
    out_path.write_text(html_text, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run_root", default="outputs/textgrad_full_prompt_mesh_problem_controlled_rag_5gpu")
    parser.add_argument("--data_csv", default="outputs/production/preprocessed/indiana_paired_samples_chexbert.csv")
    parser.add_argument("--out_dir", default="시각화")
    args = parser.parse_args()

    run_root = Path(args.run_root)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    data = pd.read_csv(args.data_csv)
    data["uid"] = data["uid"].astype(str)

    all_rows = []
    summaries = []
    for experiment in LOCALIZATION_EXPERIMENTS:
        pred_path = run_root / "experiments" / experiment / "predictions.csv"
        if not pred_path.exists():
            continue
        pred = pd.read_csv(pred_path)
        pred["uid"] = pred["uid"].astype(str)
        merged = pred.merge(data, on="uid", how="left", suffixes=("", "_gt"))
        scored_rows = []
        for _, row in merged.iterrows():
            score = best_grounding_for_row(row)
            score.update({"uid": row["uid"], "experiment": experiment, "raw_output": row.get("raw_output", "")})
            scored_rows.append(score)
        scored = pd.DataFrame(scored_rows)
        all_rows.append(scored)
        summaries.append(
            {
                "experiment": experiment,
                "rows": int(len(scored)),
                "mean_bbox_text_grounding_score": float(scored["bbox_text_grounding_score"].mean()),
                "mean_pathology_match": float(scored["best_pathology_match"].mean()),
                "mean_location_match": float(scored["best_location_match"].mean()),
                "mean_bbox_validity": float(scored["bbox_validity"].mean()),
                "location_specific_cases": int(scored["gt_location_specific"].sum()),
            }
        )

    details = pd.concat(all_rows, ignore_index=True) if all_rows else pd.DataFrame()
    summary = pd.DataFrame(summaries)
    details.to_csv(out_dir / "bbox_text_grounding_scores.csv", index=False)
    summary.to_csv(out_dir / "bbox_text_grounding_summary.csv", index=False)
    if not summary.empty:
        make_plot(summary, out_dir / "bbox_text_grounding_bar.png")
        examples = details.sort_values(["experiment", "bbox_text_grounding_score"], ascending=[True, False])
        make_html(summary, examples, out_dir / "bbox_text_grounding_report.html")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
