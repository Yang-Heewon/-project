#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""Build performance tables and HTML visualizations for the controlled RAG run."""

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

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from vision_rag_cxr.data.labeler_chexbert import CHEXBERT_LABELS
from vision_rag_cxr.prompting.parser import parse_json_output

ABNORMAL_LABELS = [label for label in CHEXBERT_LABELS if label != "No Finding"]

LABEL_SYNONYMS = {
    "Enlarged Cardiomediastinum": ["enlarged cardiomediastinum", "wide mediastinum", "mediastinal widening"],
    "Cardiomegaly": ["cardiomegaly", "enlarged heart", "cardiac enlargement", "heart size enlarged"],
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

EXPERIMENTS = [
    "image_only_localization",
    "image_only_impression",
    "unrelated_rag_localization",
    "unrelated_rag_impression",
    "related_rag_localization",
    "related_rag_impression",
]


def esc(value: Any) -> str:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return ""
    return html.escape(str(value), quote=True)


def json_loads(value: Any) -> Any:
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


def strip_fence(text: Any) -> str:
    value = "" if text is None or (isinstance(text, float) and pd.isna(text)) else str(text).strip()
    value = re.sub(r"^```(?:json)?\s*", "", value, flags=re.IGNORECASE)
    value = re.sub(r"\s*```$", "", value)
    return value.strip()


def parse_prediction(row: pd.Series) -> dict:
    parsed = json_loads(row.get("parsed_output"))
    if isinstance(parsed, dict):
        return parsed
    parsed, _ = parse_json_output(strip_fence(row.get("raw_output")))
    if isinstance(parsed, dict):
        return parsed
    return {"raw_text": strip_fence(row.get("raw_output"))}


def labels_from_prediction(pred: dict) -> set[str]:
    chunks: list[str] = []
    for key in ["image_level_labels", "global_impression_optional", "raw_text", "impression"]:
        value = pred.get(key)
        if isinstance(value, list):
            chunks.extend(str(x) for x in value)
        elif value:
            chunks.append(str(value))
    for key in ["mentioned_findings", "findings", "uncertainty_phrases"]:
        value = pred.get(key)
        if isinstance(value, list):
            chunks.extend(str(x) for x in value)
        elif value:
            chunks.append(str(value))
    lesions = pred.get("lesions", []) or []
    if isinstance(lesions, list):
        for lesion in lesions:
            if isinstance(lesion, dict):
                chunks.extend(str(lesion.get(k, "")) for k in ["label", "anatomy", "evidence"])
            else:
                chunks.append(str(lesion))

    text = " ".join(chunks).lower()
    labels = set()
    for label, synonyms in LABEL_SYNONYMS.items():
        if label.lower() in text or any(term in text for term in synonyms):
            labels.add(label)
    no_claim = bool(pred.get("no_finding_claim", False)) or "no acute" in text or "lungs are clear" in text
    if not labels and no_claim:
        labels.add("No Finding")
    if not labels:
        labels.add("No Finding")
    if labels.intersection(ABNORMAL_LABELS):
        labels.discard("No Finding")
    return labels


def label_vector(labels: set[str]) -> np.ndarray:
    return np.asarray([int(label in labels) for label in CHEXBERT_LABELS], dtype=int)


def gt_vector(value: Any) -> np.ndarray:
    parsed = json_loads(value) or {}
    return np.asarray([int(parsed.get(label, 0)) for label in CHEXBERT_LABELS], dtype=int)


def aggregate_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    tp = ((y_true == 1) & (y_pred == 1)).sum(axis=0).astype(float)
    fp = ((y_true == 0) & (y_pred == 1)).sum(axis=0).astype(float)
    fn = ((y_true == 1) & (y_pred == 0)).sum(axis=0).astype(float)

    precision_per = np.divide(tp, tp + fp, out=np.zeros_like(tp), where=(tp + fp) > 0)
    recall_per = np.divide(tp, tp + fn, out=np.zeros_like(tp), where=(tp + fn) > 0)
    f1_per = np.divide(
        2 * precision_per * recall_per,
        precision_per + recall_per,
        out=np.zeros_like(tp),
        where=(precision_per + recall_per) > 0,
    )
    tp_micro, fp_micro, fn_micro = float(tp.sum()), float(fp.sum()), float(fn.sum())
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


def bbox_validity(pred: dict) -> float:
    lesions = pred.get("lesions", []) or []
    if not isinstance(lesions, list) or not lesions:
        return 1.0
    valid = 0
    total = 0
    for lesion in lesions:
        if not isinstance(lesion, dict):
            continue
        bbox = lesion.get("bbox_norm", lesion.get("bbox"))
        total += 1
        if not isinstance(bbox, list) or len(bbox) != 4:
            continue
        try:
            vals = [float(x) for x in bbox]
        except Exception:
            continue
        if max(vals) > 1.5:
            ok = vals[2] > vals[0] and vals[3] > vals[1]
        else:
            ok = 0.0 <= vals[0] < vals[2] <= 1.0 and 0.0 <= vals[1] < vals[3] <= 1.0
        valid += int(ok)
    return float(valid / total) if total else 1.0


def score_frame(df: pd.DataFrame, group_name: str) -> tuple[dict[str, Any], pd.DataFrame]:
    rows = []
    y_true = []
    y_pred = []
    for _, row in df.iterrows():
        pred = parse_prediction(row)
        labels = labels_from_prediction(pred)
        gt = gt_vector(row.get("gt_labels"))
        pv = label_vector(labels)
        y_true.append(gt)
        y_pred.append(pv)
        abnormal_gt = gt[[CHEXBERT_LABELS.index(x) for x in ABNORMAL_LABELS]]
        abnormal_pr = pv[[CHEXBERT_LABELS.index(x) for x in ABNORMAL_LABELS]]
        tp = int(((abnormal_gt == 1) & (abnormal_pr == 1)).sum())
        fp = int(((abnormal_gt == 0) & (abnormal_pr == 1)).sum())
        fn = int(((abnormal_gt == 1) & (abnormal_pr == 0)).sum())
        sample_f1 = 1.0 if tp == fp == fn == 0 else (2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0)
        rows.append(
            {
                "uid": row.get("uid"),
                "group": group_name,
                "condition": row.get("condition", row.get("rag_mode", "")),
                "pred_labels": "|".join(sorted(labels)),
                "abnormal_f1": sample_f1,
                "bbox_validity": bbox_validity(pred),
                "retrieved_k": len(json_loads(row.get("retrieved_uids")) or []),
                "parse_ok": int(bool(pred)),
            }
        )
    y_true_arr = np.asarray(y_true, dtype=int)
    y_pred_arr = np.asarray(y_pred, dtype=int)
    metrics = aggregate_metrics(y_true_arr, y_pred_arr)
    metrics.update(
        {
            "group": group_name,
            "rows": int(len(df)),
            "unique_uids": int(df["uid"].nunique()) if "uid" in df.columns else int(len(df)),
            "mean_abnormal_f1": float(np.mean([r["abnormal_f1"] for r in rows])) if rows else 0.0,
            "mean_bbox_validity": float(np.mean([r["bbox_validity"] for r in rows])) if rows else np.nan,
            "mean_retrieved_k": float(np.mean([r["retrieved_k"] for r in rows])) if rows else 0.0,
        }
    )
    return metrics, pd.DataFrame(rows)


def read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8") if path.exists() else ""


def make_bar(df: pd.DataFrame, metric: str, out_path: Path, title: str) -> None:
    fig, ax = plt.subplots(figsize=(11, 5.5))
    values = df[metric].to_numpy()
    labels = df["group"].str.replace("_", "\n").to_list()
    colors = ["#476A8F" if "image_only" in g else "#9A6A3A" if "unrelated" in g else "#2F7D5A" for g in df["group"]]
    ax.bar(range(len(values)), values, color=colors)
    ax.set_xticks(range(len(values)))
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylim(0, max(1.0, float(np.nanmax(values)) * 1.15))
    ax.set_ylabel(metric)
    ax.set_title(title)
    ax.grid(axis="y", alpha=0.25)
    for i, v in enumerate(values):
        ax.text(i, v + 0.015, f"{v:.3f}", ha="center", va="bottom", fontsize=9)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def make_final_delta(final_scores: pd.DataFrame, out_path: Path) -> dict[str, float]:
    wide = final_scores.pivot(index="uid", columns="condition", values="abnormal_f1")
    if {"no_rag", "vision_rag"}.issubset(set(wide.columns)):
        wide["delta"] = wide["vision_rag"] - wide["no_rag"]
    else:
        wide["delta"] = np.nan
    fig, ax = plt.subplots(figsize=(8, 5))
    deltas = wide["delta"].dropna().to_numpy()
    ax.hist(deltas, bins=31, color="#3F6F8F", edgecolor="white")
    ax.axvline(0, color="#222", linewidth=1)
    ax.axvline(float(np.mean(deltas)) if len(deltas) else 0.0, color="#B24745", linewidth=2)
    ax.set_title("Final paired delta: Vision-RAG abnormal F1 minus No-RAG")
    ax.set_xlabel("Delta")
    ax.set_ylabel("Number of cases")
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    return {
        "n_pairs": int(wide["delta"].notna().sum()),
        "mean_delta": float(np.nanmean(wide["delta"])),
        "median_delta": float(np.nanmedian(wide["delta"])),
        "improved_count": int((wide["delta"] > 0).sum()),
        "same_count": int((wide["delta"] == 0).sum()),
        "worse_count": int((wide["delta"] < 0).sum()),
    }


def html_report(metrics: pd.DataFrame, final_delta: dict[str, float], out_dir: Path, run_root: Path) -> str:
    table = metrics.copy()
    table_html = table.to_html(index=False, float_format=lambda x: f"{x:.4f}", classes="metrics")
    cards = "".join(
        f"<article><b>{esc(row.group)}</b><span>micro F1 {row.micro_f1:.3f}</span><span>abnormal F1 {row.mean_abnormal_f1:.3f}</span></article>"
        for row in table.itertuples()
    )
    return f"""<!doctype html>
<html lang="ko">
<head>
<meta charset="utf-8">
<title>Vision-RAG Controlled Experiment Report</title>
<style>
body {{ margin:0; font-family:Arial, sans-serif; background:#f5f7fb; color:#17202a; }}
header {{ padding:26px 32px; background:white; border-bottom:1px solid #d8dee9; }}
h1 {{ margin:0; font-size:26px; }}
.sub {{ color:#667085; margin-top:8px; }}
main {{ padding:24px 32px 48px; }}
.cards {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(230px,1fr)); gap:12px; margin:18px 0; }}
article {{ background:white; border:1px solid #d8dee9; border-radius:8px; padding:14px; display:flex; flex-direction:column; gap:8px; }}
.panel {{ background:white; border:1px solid #d8dee9; border-radius:8px; padding:18px; margin:18px 0; }}
.metrics {{ border-collapse:collapse; width:100%; font-size:13px; }}
.metrics th,.metrics td {{ border-bottom:1px solid #e5e7eb; padding:8px; text-align:right; }}
.metrics th:first-child,.metrics td:first-child {{ text-align:left; }}
img {{ max-width:100%; border:1px solid #d8dee9; border-radius:8px; background:white; }}
code {{ background:#eef2f7; padding:2px 5px; border-radius:4px; }}
ul {{ line-height:1.6; }}
</style>
</head>
<body>
<header>
<h1>TextGrad Prompt + MeSH/Problems Controlled RAG 결과</h1>
<div class="sub">run_root: <code>{esc(run_root)}</code></div>
</header>
<main>
<section class="panel">
<h2>핵심 요약</h2>
<ul>
<li>현재 RAG는 최종 image-embedding Vision-RAG가 아니라, GT MeSH/Problems를 쓰는 controlled/oracle retrieval이다.</li>
<li>Prompt optimization은 full inference 1022개에서 lesion-preservation gate를 통과한 prompt를 사용했다.</li>
<li>Final paired comparison은 No-RAG와 controlled RAG를 같은 UID에서 직접 비교한다.</li>
<li>Final paired delta 평균: <b>{final_delta.get("mean_delta", float("nan")):.4f}</b>, improved/same/worse: <b>{final_delta.get("improved_count", 0)}/{final_delta.get("same_count", 0)}/{final_delta.get("worse_count", 0)}</b></li>
</ul>
</section>
<div class="cards">{cards}</div>
<section class="panel"><h2>Metric Table</h2>{table_html}</section>
<section class="panel"><h2>Micro F1</h2><img src="micro_f1_bar.png"></section>
<section class="panel"><h2>Mean Abnormal-label F1</h2><img src="abnormal_f1_bar.png"></section>
<section class="panel"><h2>Final Paired Delta</h2><img src="final_delta_hist.png"></section>
</main>
</body>
</html>"""


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run_root", default="outputs/textgrad_full_prompt_mesh_problem_controlled_rag_5gpu")
    parser.add_argument("--textgrad_root", default="outputs/textgrad_full_inference_5gpu_epochs")
    parser.add_argument("--out_dir", default="시각화")
    args = parser.parse_args()

    run_root = Path(args.run_root)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    metric_rows = []
    score_frames = []
    for name in EXPERIMENTS:
        path = run_root / "experiments" / name / "predictions.csv"
        if not path.exists():
            continue
        df = pd.read_csv(path)
        metrics, scores = score_frame(df, name)
        metric_rows.append(metrics)
        score_frames.append(scores)

    final_path = run_root / "final_rag_vs_no_rag" / "predictions.csv"
    final_delta = {}
    if final_path.exists():
        final_df = pd.read_csv(final_path)
        for condition, df_condition in final_df.groupby("condition"):
            metrics, scores = score_frame(df_condition, f"final_{condition}")
            metric_rows.append(metrics)
            score_frames.append(scores)
        final_scores = pd.concat([s for s in score_frames if s["group"].str.startswith("final_").any()], ignore_index=True)
        final_delta = make_final_delta(final_scores, out_dir / "final_delta_hist.png")

    metrics_df = pd.DataFrame(metric_rows)
    scores_df = pd.concat(score_frames, ignore_index=True) if score_frames else pd.DataFrame()
    metrics_df.to_csv(out_dir / "performance_metrics.csv", index=False)
    scores_df.to_csv(out_dir / "per_sample_scores.csv", index=False)

    if not metrics_df.empty:
        make_bar(metrics_df, "micro_f1", out_dir / "micro_f1_bar.png", "14-label micro F1 by experiment")
        make_bar(metrics_df, "mean_abnormal_f1", out_dir / "abnormal_f1_bar.png", "Mean abnormal-label F1 by experiment")

    summary = {
        "run_root": str(run_root),
        "rag_db_summary": read_text(run_root / "rag" / "db_summary.md"),
        "textgrad_epoch_summary_csv": read_text(Path(args.textgrad_root) / "epoch_summary" / "textgrad_epoch_summary.csv"),
        "final_delta": final_delta,
        "metric_csv": str(out_dir / "performance_metrics.csv"),
        "per_sample_csv": str(out_dir / "per_sample_scores.csv"),
    }
    (out_dir / "analysis_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "report.html").write_text(html_report(metrics_df, final_delta, out_dir, run_root), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
