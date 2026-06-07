#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""Make image-only vs related-RAG bbox overlay examples for audit/review."""

from __future__ import annotations

import argparse
import html
import json
import math
import re
from pathlib import Path
from typing import Any

import pandas as pd
from PIL import Image, ImageDraw, ImageFont


def esc(value: Any) -> str:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return ""
    return html.escape(str(value), quote=True)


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
        x1, y1, x2, y2 = vals[0] * w, vals[1] * h, vals[2] * w, vals[3] * h
    else:
        x1, y1, x2, y2 = vals
    x1 = max(0, min(w - 1, int(round(x1))))
    y1 = max(0, min(h - 1, int(round(y1))))
    x2 = max(0, min(w - 1, int(round(x2))))
    y2 = max(0, min(h - 1, int(round(y2))))
    if x2 <= x1 or y2 <= y1:
        return None
    return x1, y1, x2, y2


def lesions(pred: dict) -> list[dict]:
    value = pred.get("lesions", [])
    return value if isinstance(value, list) else []


def short_text(value: Any, n: int = 260) -> str:
    text = "" if value is None or (isinstance(value, float) and pd.isna(value)) else str(value)
    text = re.sub(r"\s+", " ", text).strip()
    return text if len(text) <= n else text[:n].rstrip() + " ..."


def draw_overlay(image_path: Path, raw_output: Any, title: str, color: str) -> tuple[Image.Image, list[str]]:
    image = Image.open(image_path).convert("RGB")
    image.thumbnail((720, 720))
    w, h = image.size
    canvas = Image.new("RGB", (w, h + 70), "white")
    canvas.paste(image, (0, 70))
    draw = ImageDraw.Draw(canvas)
    draw.rectangle([0, 0, w, 70], fill="#111827")
    draw.text((12, 12), title, fill="white")
    pred = parse_jsonish(raw_output)
    notes = []
    for idx, lesion in enumerate(lesions(pred), start=1):
        if not isinstance(lesion, dict):
            continue
        bbox = lesion.get("bbox_norm", lesion.get("bbox"))
        pix = bbox_to_pixels(bbox, w, h)
        label = str(lesion.get("label", "lesion"))
        anatomy = str(lesion.get("anatomy", ""))
        evidence = short_text(lesion.get("evidence", ""), 180)
        notes.append(f"{idx}. {label} @ {anatomy} bbox={bbox} evidence={evidence}")
        if pix is None:
            continue
        x1, y1, x2, y2 = pix
        y1 += 70
        y2 += 70
        draw.rectangle([x1, y1, x2, y2], outline=color, width=4)
        tag = f"{idx}. {label}"
        tw = min(w - x1 - 2, max(90, 7 * len(tag) + 16))
        draw.rectangle([x1, max(70, y1 - 24), x1 + tw, y1], fill=color)
        draw.text((x1 + 5, max(72, y1 - 20)), tag, fill="white")
    if not notes:
        notes.append("No lesion boxes returned.")
    return canvas, notes


def concat_side_by_side(left: Image.Image, right: Image.Image) -> Image.Image:
    h = max(left.height, right.height)
    out = Image.new("RGB", (left.width + right.width + 14, h), "#f3f4f6")
    out.paste(left, (0, 0))
    out.paste(right, (left.width + 14, 0))
    return out


def select_cases(scores: pd.DataFrame, n: int) -> pd.DataFrame:
    wide = scores.pivot_table(
        index="uid",
        columns="experiment",
        values="bbox_text_grounding_score",
        aggfunc="first",
    ).reset_index()
    for col in ["image_only_localization", "related_rag_localization", "unrelated_rag_localization"]:
        if col not in wide.columns:
            wide[col] = 0.0
    wide["delta_related_vs_image"] = wide["related_rag_localization"] - wide["image_only_localization"]
    return wide.sort_values(
        ["delta_related_vs_image", "related_rag_localization", "image_only_localization"],
        ascending=[False, False, True],
    ).head(n)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run_root", default="outputs/textgrad_full_prompt_mesh_problem_controlled_rag_5gpu")
    parser.add_argument("--data_csv", default="outputs/production/preprocessed/indiana_paired_samples_chexbert.csv")
    parser.add_argument("--scores_csv", default="시각화/bbox_text_grounding_scores.csv")
    parser.add_argument("--out_dir", default="시각화/case_overlays")
    parser.add_argument("--num_cases", type=int, default=18)
    args = parser.parse_args()

    run_root = Path(args.run_root)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    data = pd.read_csv(args.data_csv)
    data["uid"] = data["uid"].astype(str)
    data_by_uid = data.set_index("uid")

    scores = pd.read_csv(args.scores_csv)
    scores["uid"] = scores["uid"].astype(str)
    selected = select_cases(scores, args.num_cases)

    pred_files = {
        "image_only": run_root / "experiments" / "image_only_localization" / "predictions.csv",
        "related_rag": run_root / "experiments" / "related_rag_localization" / "predictions.csv",
    }
    preds = {}
    for key, path in pred_files.items():
        df = pd.read_csv(path)
        df["uid"] = df["uid"].astype(str)
        preds[key] = df.set_index("uid")

    rows = []
    for rank, row in enumerate(selected.itertuples(index=False), start=1):
        uid = str(row.uid)
        if uid not in data_by_uid.index or uid not in preds["image_only"].index or uid not in preds["related_rag"].index:
            continue
        gt = data_by_uid.loc[uid]
        image_path = Path(str(gt["frontal_path"]))
        image_raw = preds["image_only"].loc[uid]["raw_output"]
        related_raw = preds["related_rag"].loc[uid]["raw_output"]
        left, left_notes = draw_overlay(image_path, image_raw, f"UID {uid} | Image only", "#b42318")
        right, right_notes = draw_overlay(image_path, related_raw, f"UID {uid} | Related RAG", "#087443")
        combined = concat_side_by_side(left, right)
        image_name = f"case_{rank:02d}_uid_{uid}.jpg"
        combined.save(out_dir / image_name, quality=92)
        rows.append(
            {
                "rank": rank,
                "uid": uid,
                "image": image_name,
                "image_only_score": getattr(row, "image_only_localization"),
                "related_score": getattr(row, "related_rag_localization"),
                "delta": getattr(row, "delta_related_vs_image"),
                "mesh": gt.get("mesh", gt.get("MeSH", "")),
                "problems": gt.get("problems", gt.get("Problems", "")),
                "findings": gt.get("findings", ""),
                "impression": gt.get("impression", ""),
                "image_only_notes": "\n".join(left_notes),
                "related_notes": "\n".join(right_notes),
            }
        )

    cases = pd.DataFrame(rows)
    cases.to_csv(out_dir / "selected_bbox_cases.csv", index=False)
    cards = []
    for item in rows:
        cards.append(
            f"""
            <section class="case">
              <h2>Case {item['rank']} | UID {esc(item['uid'])}</h2>
              <div class="metrics">image-only {item['image_only_score']:.3f} -> related {item['related_score']:.3f} | delta {item['delta']:.3f}</div>
              <img src="{esc(item['image'])}" alt="bbox overlay">
              <div class="grid">
                <article><h3>GT MeSH / Problems</h3><p>{esc(item['mesh'])}</p><p>{esc(item['problems'])}</p></article>
                <article><h3>GT Findings / Impression</h3><p>{esc(short_text(item['findings'], 520))}</p><p><b>{esc(short_text(item['impression'], 360))}</b></p></article>
                <article><h3>Image-only lesions</h3><pre>{esc(item['image_only_notes'])}</pre></article>
                <article><h3>Related-RAG lesions</h3><pre>{esc(item['related_notes'])}</pre></article>
              </div>
            </section>
            """
        )

    html_text = f"""<!doctype html>
<html lang="ko">
<head>
<meta charset="utf-8">
<title>Image-only vs Related-RAG BBox Cases</title>
<style>
body {{ margin:0; font-family:Arial, sans-serif; background:#f6f8fb; color:#17202a; }}
header {{ background:white; border-bottom:1px solid #d9e0ea; padding:24px 30px; }}
main {{ padding:24px 30px 52px; }}
.case {{ background:white; border:1px solid #d9e0ea; border-radius:8px; padding:18px; margin-bottom:22px; }}
h1,h2,h3 {{ margin-top:0; }}
.metrics {{ color:#155eef; font-weight:700; margin-bottom:12px; }}
img {{ max-width:100%; border:1px solid #d9e0ea; border-radius:6px; }}
.grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(260px,1fr)); gap:12px; margin-top:14px; }}
article {{ border:1px solid #e5e7eb; border-radius:6px; padding:12px; background:#fbfcfe; }}
pre {{ white-space:pre-wrap; font-size:12px; line-height:1.45; }}
p {{ line-height:1.45; }}
</style>
</head>
<body>
<header>
<h1>Image-only vs Related-RAG BBox 실제 사례</h1>
<p>선택 기준: related-RAG의 bbox-text grounding score가 image-only보다 크게 개선된 UID.</p>
<p>빨간 박스 = image-only, 초록 박스 = related-RAG. 이 시각화는 공식 GT bbox IoU가 아니라 MeSH/Problems/findings/impression 기반 human-audit 보조자료다.</p>
</header>
<main>{''.join(cards)}</main>
</body></html>"""
    (out_dir / "bbox_case_comparison.html").write_text(html_text, encoding="utf-8")
    print(f"saved: {out_dir / 'bbox_case_comparison.html'}")
    print(f"saved: {out_dir / 'selected_bbox_cases.csv'}")


if __name__ == "__main__":
    main()
