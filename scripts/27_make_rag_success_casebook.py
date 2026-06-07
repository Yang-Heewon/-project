#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""Create an embedded HTML casebook for image-only failures rescued by related RAG."""

from __future__ import annotations

import argparse
import base64
import html
import json
import math
import re
from pathlib import Path
from typing import Any

import pandas as pd
from PIL import Image, ImageDraw


ABNORMAL_LABELS = [
    "Enlarged Cardiomediastinum",
    "Cardiomegaly",
    "Lung Lesion",
    "Lung Opacity",
    "Edema",
    "Consolidation",
    "Pneumonia",
    "Atelectasis",
    "Pneumothorax",
    "Pleural Effusion",
    "Pleural Other",
    "Fracture",
    "Support Devices",
]

LABEL_SYNONYMS = {
    "Cardiomegaly": ["cardiomegaly", "enlarged heart", "heart appears enlarged"],
    "Lung Opacity": ["opacity", "opacities", "infiltrate", "airspace"],
    "Edema": ["edema", "vascular congestion"],
    "Pneumonia": ["pneumonia"],
    "Pneumothorax": ["pneumothorax", "ptx"],
    "Pleural Effusion": ["effusion"],
    "Atelectasis": ["atelectasis"],
    "Lung Lesion": ["nodule", "mass", "lesion"],
    "Fracture": ["fracture"],
    "Support Devices": ["device", "tube", "line", "pacemaker", "sternotomy"],
}


def esc(value: Any) -> str:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return ""
    return html.escape(str(value), quote=True)


def short(value: Any, n: int = 360) -> str:
    text = "" if value is None or (isinstance(value, float) and pd.isna(value)) else str(value)
    text = re.sub(r"\s+", " ", text).strip()
    return text if len(text) <= n else text[:n].rstrip() + " ..."


def parse_jsonish(value: Any) -> dict:
    if isinstance(value, dict):
        return value
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return {}
    text = str(value).strip()
    text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\s*```$", "", text)
    try:
        return json.loads(text)
    except Exception:
        start = text.find("{")
        end = text.rfind("}")
        if 0 <= start < end:
            try:
                return json.loads(text[start : end + 1])
            except Exception:
                return {}
    return {}


def parse_listish(value: Any) -> list:
    parsed = None
    try:
        parsed = json.loads(str(value))
    except Exception:
        parsed = None
    return parsed if isinstance(parsed, list) else []


def active_gt_labels(value: Any) -> set[str]:
    parsed = parse_jsonish(value)
    return {label for label in ABNORMAL_LABELS if int(parsed.get(label, 0)) == 1}


def pred_labels(raw: Any) -> set[str]:
    pred = parse_jsonish(raw)
    chunks: list[str] = []
    for key in ["image_level_labels", "global_impression_optional", "impression", "raw_text"]:
        value = pred.get(key)
        if isinstance(value, list):
            chunks.extend(str(x) for x in value)
        elif value:
            chunks.append(str(value))
    lesions = pred.get("lesions", [])
    if isinstance(lesions, list):
        for lesion in lesions:
            if isinstance(lesion, dict):
                chunks.extend(str(lesion.get(k, "")) for k in ["label", "anatomy", "evidence"])
    text = " ".join(chunks).lower()
    found = set()
    for label, terms in LABEL_SYNONYMS.items():
        if label.lower() in text or any(term in text for term in terms):
            found.add(label)
    return found


def lesion_notes(raw: Any) -> str:
    pred = parse_jsonish(raw)
    lesions = pred.get("lesions", [])
    if not isinstance(lesions, list) or not lesions:
        return "No lesion boxes returned."
    lines = []
    for idx, lesion in enumerate(lesions, start=1):
        if not isinstance(lesion, dict):
            continue
        lines.append(
            f"{idx}. {lesion.get('label', 'lesion')} @ {lesion.get('anatomy', '')} "
            f"bbox={lesion.get('bbox_norm', lesion.get('bbox', ''))} "
            f"evidence={short(lesion.get('evidence', ''), 180)}"
        )
    return "\n".join(lines) if lines else "No parsable lesion boxes."


def bbox_to_pixels(bbox: Any, w: int, h: int) -> tuple[int, int, int, int] | None:
    if not isinstance(bbox, list) or len(bbox) != 4:
        return None
    try:
        vals = [float(x) for x in bbox]
    except Exception:
        return None
    if vals[2] <= vals[0] or vals[3] <= vals[1]:
        return None
    if max(vals) <= 1.5:
        vals = [vals[0] * w, vals[1] * h, vals[2] * w, vals[3] * h]
    x1, y1, x2, y2 = [int(round(x)) for x in vals]
    x1, x2 = max(0, min(w - 1, x1)), max(0, min(w - 1, x2))
    y1, y2 = max(0, min(h - 1, y1)), max(0, min(h - 1, y2))
    return (x1, y1, x2, y2) if x2 > x1 and y2 > y1 else None


def draw_single(image_path: Path, raw: Any, title: str, color: str) -> Image.Image:
    im = Image.open(image_path).convert("RGB")
    im.thumbnail((680, 680))
    w, h = im.size
    canvas = Image.new("RGB", (w, h + 70), "white")
    canvas.paste(im, (0, 70))
    draw = ImageDraw.Draw(canvas)
    draw.rectangle([0, 0, w, 70], fill="#111827")
    draw.text((12, 12), title, fill="white")
    pred = parse_jsonish(raw)
    lesions = pred.get("lesions", [])
    if not isinstance(lesions, list) or not lesions:
        draw.text((12, 38), "No lesion boxes returned", fill="#d1fae5")
        return canvas
    for idx, lesion in enumerate(lesions, start=1):
        if not isinstance(lesion, dict):
            continue
        bbox = lesion.get("bbox_norm", lesion.get("bbox"))
        pix = bbox_to_pixels(bbox, w, h)
        if pix is None:
            continue
        x1, y1, x2, y2 = pix
        y1 += 70
        y2 += 70
        draw.rectangle([x1, y1, x2, y2], outline=color, width=4)
        label = f"{idx}. {lesion.get('label', 'lesion')}"
        draw.rectangle([x1, max(70, y1 - 24), min(w - 1, x1 + max(120, len(label) * 8)), y1], fill=color)
        draw.text((x1 + 5, max(72, y1 - 20)), label, fill="white")
    return canvas


def combine(left: Image.Image, right: Image.Image) -> Image.Image:
    h = max(left.height, right.height)
    out = Image.new("RGB", (left.width + right.width + 14, h), "#f3f4f6")
    out.paste(left, (0, 0))
    out.paste(right, (left.width + 14, 0))
    return out


def image_data_uri(image: Image.Image) -> str:
    import io

    buf = io.BytesIO()
    image.save(buf, format="JPEG", quality=90)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def load_support_metadata(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    try:
        df = pd.read_parquet(path)
    except ImportError:
        fallback = path.with_name("support_metadata_preview.csv")
        if not fallback.exists():
            return pd.DataFrame()
        df = pd.read_csv(fallback)
    df["uid"] = df["uid"].astype(str)
    return df.set_index("uid", drop=False)


def support_block(retrieved_uids: list, support: pd.DataFrame) -> str:
    rows = []
    for rank, uid in enumerate(retrieved_uids[:3], start=1):
        uid = str(uid)
        if uid not in support.index:
            continue
        item = support.loc[uid]
        rows.append(
            f"<li><b>#{rank} UID {esc(uid)}</b> "
            f"<span>MeSH: {esc(short(item.get('mesh', item.get('MeSH', '')), 120))}</span><br>"
            f"<span>Problems: {esc(short(item.get('problems', item.get('Problems', '')), 120))}</span><br>"
            f"<span>Impression: {esc(short(item.get('impression', ''), 180))}</span></li>"
        )
    return "<ol>" + "".join(rows) + "</ol>" if rows else "<p class='muted'>No retrieved support metadata available.</p>"


def explanation(gt_labels: set[str], image_labels: set[str], related_labels: set[str], image_notes: str, related_notes: str) -> tuple[str, str, str]:
    if not gt_labels:
        image_reason = "Image-only produced lesion boxes in a GT-normal study, so this is a false-positive localization/reporting failure."
        related_reason = "Related-RAG returned no lesion boxes, which is consistent with normal MeSH/Problems and impression cues."
        interpretation = "This example supports the claim that related examples can suppress unsupported lesion boxes in normal studies."
    else:
        wrong = sorted(image_labels - gt_labels)
        missed = sorted(gt_labels - image_labels)
        recovered = sorted(related_labels & gt_labels)
        image_reason = (
            "Image-only did not align with GT pathology cues. "
            f"Missed GT labels: {', '.join(missed) or 'none'}; unsupported predicted labels: {', '.join(wrong) or 'none'}."
        )
        related_reason = (
            "Related-RAG anchors the output to clinically similar examples. "
            f"Recovered GT-consistent labels: {', '.join(recovered) or 'none'}."
        )
        interpretation = (
            "This example is useful as qualitative evidence that retrieval examples act as pathology/anatomy anchors, "
            "not merely report-style references."
        )
    if "No lesion boxes returned" in related_notes and gt_labels:
        related_reason += " Note: related-RAG still missed visible lesion boxes here, so this case should be treated cautiously."
    return image_reason, related_reason, interpretation


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run_root", default="outputs/textgrad_full_prompt_mesh_problem_controlled_rag_5gpu")
    parser.add_argument("--data_csv", default="outputs/production/preprocessed/indiana_paired_samples_chexbert.csv")
    parser.add_argument("--scores_csv", default="시각화/bbox_text_grounding_scores.csv")
    parser.add_argument("--out_html", default="시각화/case_overlays/rag_success_explanations_embedded.html")
    parser.add_argument("--num_normal", type=int, default=6)
    parser.add_argument("--num_abnormal", type=int, default=10)
    args = parser.parse_args()

    run_root = Path(args.run_root)
    out_html = Path(args.out_html)
    out_html.parent.mkdir(parents=True, exist_ok=True)

    data = pd.read_csv(args.data_csv)
    data["uid"] = data["uid"].astype(str)
    data_by_uid = data.set_index("uid")

    scores = pd.read_csv(args.scores_csv)
    scores["uid"] = scores["uid"].astype(str)
    score_wide = scores.pivot_table(index="uid", columns="experiment", values="bbox_text_grounding_score", aggfunc="first").fillna(0.0)
    score_wide["delta"] = score_wide.get("related_rag_localization", 0.0) - score_wide.get("image_only_localization", 0.0)
    score_wide = score_wide.reset_index()

    image_pred = pd.read_csv(run_root / "experiments" / "image_only_localization" / "predictions.csv")
    related_pred = pd.read_csv(run_root / "experiments" / "related_rag_localization" / "predictions.csv")
    image_pred["uid"] = image_pred["uid"].astype(str)
    related_pred["uid"] = related_pred["uid"].astype(str)
    image_by_uid = image_pred.set_index("uid")
    related_by_uid = related_pred.set_index("uid")
    support = load_support_metadata(run_root / "rag" / "support_metadata.parquet")

    candidates = []
    for row in score_wide.itertuples(index=False):
        uid = str(row.uid)
        if uid not in data_by_uid.index or uid not in image_by_uid.index or uid not in related_by_uid.index:
            continue
        gt_set = active_gt_labels(data_by_uid.loc[uid].get("chexbert_labels_binary"))
        candidates.append(
            {
                "uid": uid,
                "is_normal": len(gt_set) == 0,
                "image_score": float(getattr(row, "image_only_localization", 0.0)),
                "related_score": float(getattr(row, "related_rag_localization", 0.0)),
                "delta": float(getattr(row, "delta", 0.0)),
                "gt_labels": gt_set,
            }
        )
    cand = pd.DataFrame(candidates)
    normal = cand[(cand["is_normal"]) & (cand["image_score"] <= 0.0) & (cand["related_score"] >= 1.0)]
    abnormal = cand[(~cand["is_normal"]) & (cand["image_score"] <= 0.0) & (cand["related_score"] >= 0.33)]
    selected = pd.concat(
        [
            normal.sort_values(["delta", "related_score"], ascending=False).head(args.num_normal),
            abnormal.sort_values(["delta", "related_score"], ascending=False).head(args.num_abnormal),
        ],
        ignore_index=True,
    )

    cards = []
    case_rows = []
    for idx, row in enumerate(selected.itertuples(index=False), start=1):
        uid = str(row.uid)
        gt = data_by_uid.loc[uid]
        image_row = image_by_uid.loc[uid]
        related_row = related_by_uid.loc[uid]
        image_raw = image_row["raw_output"]
        related_raw = related_row["raw_output"]
        image_labels = pred_labels(image_raw)
        related_labels = pred_labels(related_raw)
        image_notes = lesion_notes(image_raw)
        related_notes = lesion_notes(related_raw)
        image_reason, related_reason, interpretation = explanation(row.gt_labels, image_labels, related_labels, image_notes, related_notes)

        overlay = combine(
            draw_single(Path(str(gt["frontal_path"])), image_raw, f"UID {uid} | Image-only", "#b42318"),
            draw_single(Path(str(gt["frontal_path"])), related_raw, f"UID {uid} | Related-RAG", "#087443"),
        )
        uri = image_data_uri(overlay)
        retrieved_uids = parse_listish(related_row.get("retrieved_uids", "[]"))
        category = "Normal false-positive suppressed" if row.is_normal else "Abnormal pathology/box recovered"
        case_rows.append(
            {
                "rank": idx,
                "uid": uid,
                "category": category,
                "image_score": row.image_score,
                "related_score": row.related_score,
                "delta": row.delta,
                "gt_labels": "|".join(sorted(row.gt_labels)) or "No Finding",
                "image_pred_labels": "|".join(sorted(image_labels)) or "No Finding",
                "related_pred_labels": "|".join(sorted(related_labels)) or "No Finding",
                "image_reason": image_reason,
                "related_reason": related_reason,
                "interpretation": interpretation,
            }
        )
        cards.append(
            f"""
            <section class="case">
              <div class="case-head">
                <h2>Case {idx}: UID {esc(uid)}</h2>
                <span>{esc(category)}</span>
              </div>
              <div class="score">bbox-text score: image-only {row.image_score:.3f} -> related-RAG {row.related_score:.3f} | delta {row.delta:.3f}</div>
              <img src="{uri}" alt="embedded bbox comparison">
              <div class="grid">
                <article><h3>GT cues</h3>
                  <p><b>Labels:</b> {esc('|'.join(sorted(row.gt_labels)) or 'No Finding')}</p>
                  <p><b>MeSH:</b> {esc(short(gt.get('mesh', gt.get('MeSH', '')), 240))}</p>
                  <p><b>Problems:</b> {esc(short(gt.get('problems', gt.get('Problems', '')), 240))}</p>
                  <p><b>Impression:</b> {esc(short(gt.get('impression', ''), 320))}</p>
                </article>
                <article><h3>Why image-only failed</h3><p>{esc(image_reason)}</p><pre>{esc(image_notes)}</pre></article>
                <article><h3>Why related-RAG helped</h3><p>{esc(related_reason)}</p><pre>{esc(related_notes)}</pre></article>
                <article><h3>Retrieved evidence</h3>{support_block(retrieved_uids, support)}</article>
              </div>
              <div class="interpretation"><b>Reviewer-facing interpretation:</b> {esc(interpretation)}</div>
            </section>
            """
        )

    pd.DataFrame(case_rows).to_csv(out_html.parent / "rag_success_explanations_cases.csv", index=False)
    html_text = f"""<!doctype html>
<html lang="ko">
<head>
<meta charset="utf-8">
<title>RAG Success Explanations</title>
<style>
body {{ margin:0; font-family:Arial, sans-serif; background:#f6f8fb; color:#17202a; }}
header {{ background:white; border-bottom:1px solid #d9e0ea; padding:26px 32px; }}
main {{ padding:24px 32px 56px; }}
.case {{ background:white; border:1px solid #d9e0ea; border-radius:8px; padding:18px; margin-bottom:24px; }}
.case-head {{ display:flex; justify-content:space-between; gap:16px; align-items:baseline; }}
.case-head span {{ color:#155eef; font-weight:700; }}
h1,h2,h3 {{ margin-top:0; }}
.score {{ color:#087443; font-weight:700; margin:8px 0 14px; }}
img {{ width:100%; border:1px solid #d9e0ea; border-radius:6px; }}
.grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(280px,1fr)); gap:12px; margin-top:14px; }}
article {{ border:1px solid #e5e7eb; border-radius:6px; padding:12px; background:#fbfcfe; }}
pre {{ white-space:pre-wrap; font-size:12px; line-height:1.45; }}
li {{ margin-bottom:10px; }}
.interpretation {{ margin-top:12px; background:#eef6ff; border-left:4px solid #155eef; padding:12px; }}
.muted {{ color:#667085; }}
</style>
</head>
<body>
<header>
<h1>Image-only 실패 -> Related-RAG 성공 사례집</h1>
<p>이 HTML은 이미지 파일을 링크하지 않고 모든 bbox overlay 이미지를 base64로 내장한다.</p>
<p>선택 기준: image-only bbox-text grounding score가 낮고, related-RAG score가 높아진 case. 정상 false-positive suppression과 abnormal pathology recovery를 분리해 포함했다.</p>
</header>
<main>{''.join(cards)}</main>
</body>
</html>"""
    out_html.write_text(html_text, encoding="utf-8")
    print(f"saved: {out_html}")
    print(f"saved: {out_html.parent / 'rag_success_explanations_cases.csv'}")
    print(f"cases: {len(case_rows)}")


if __name__ == "__main__":
    main()
