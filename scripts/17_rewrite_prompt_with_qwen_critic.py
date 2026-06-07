#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""Rewrite a prompt STYLE_PROFILE with Qwen critic from dev-set failures.

이 스크립트는 TextGrad의 핵심 아이디어인 "critic feedback -> prompt variable update"를
프로젝트 코드 안에서 분리해 둔 단계다. MedGemma inference는 여기서 하지 않고,
이미 저장된 dev-set prediction/score CSV를 Qwen critic에게 요약해 다음 candidate prompt를 만든다.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from vision_rag_cxr.models.critic_factory import build_critic
from vision_rag_cxr.prompting.prompt_templates import BASE_STYLE_PROFILE
from vision_rag_cxr.utils.io import ensure_dir, load_yaml

DEFAULT_STYLE = """You are a careful chest X-ray assistant.
Use only the provided frontal and lateral images.
Generate clinically faithful chest X-ray outputs.
Do not suppress visible abnormalities to make the report sound normal or cleaner.
Preserve CheXbert/CheXpert 14-label abnormal findings and lesion/anatomy consistency.
If an abnormality is visible, keep it in the lesion evidence even when the final impression is concise.
Avoid inventing findings not supported by the image."""


def _safe_json(value: Any) -> Any:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return None
    if isinstance(value, (dict, list)):
        return value
    try:
        return json.loads(str(value))
    except Exception:
        return str(value)[:2000]


def _load_style(path: str | None) -> str:
    if path and Path(path).exists():
        return Path(path).read_text(encoding="utf-8").strip()
    return DEFAULT_STYLE or BASE_STYLE_PROFILE


def _extract_style_profile(text: str) -> str:
    """Qwen 출력에서 실제 STYLE_PROFILE만 보수적으로 추출한다."""
    raw = str(text or "").strip()
    start = raw.find("<STYLE_PROFILE>")
    end = raw.find("</STYLE_PROFILE>")
    if start >= 0 and end > start:
        return raw[start + len("<STYLE_PROFILE>"):end].strip()

    # fallback: reasoning trace가 섞이면 실험용 prompt에 그대로 들어가지 않도록 제거한다.
    lower = raw.lower()
    for marker in ["revised style_profile:", "revised style profile:", "style_profile:", "style profile:"]:
        pos = lower.rfind(marker)
        if pos >= 0:
            return raw[pos + len(marker):].strip().strip("`").strip()
    if "thinking process:" in lower:
        lines = [line for line in raw.splitlines() if not line.strip().lower().startswith(("thinking process", "analysis:"))]
        raw = "\n".join(lines).strip()
    return raw.strip("`").strip()


def _compact_model_output(value: Any) -> Any:
    """critic 입력이 너무 길어져 attention이 터지지 않도록 VLM output을 요약한다."""
    parsed = _safe_json(value)
    if not isinstance(parsed, dict):
        return str(parsed)[:600]
    lesions = parsed.get("lesions", []) or []
    compact_lesions = []
    if isinstance(lesions, list):
        for lesion in lesions[:4]:
            if isinstance(lesion, dict):
                compact_lesions.append({
                    "label": lesion.get("label"),
                    "anatomy": lesion.get("anatomy"),
                    "view": lesion.get("view"),
                    "confidence": lesion.get("confidence"),
                    "evidence": str(lesion.get("evidence", ""))[:240],
                    "bbox_norm": lesion.get("bbox_norm", lesion.get("bbox")),
                })
            else:
                compact_lesions.append(str(lesion)[:240])
    return {
        "image_level_labels": parsed.get("image_level_labels"),
        "no_finding_claim": parsed.get("no_finding_claim"),
        "global_impression_optional": str(parsed.get("global_impression_optional", ""))[:360],
        "lesions": compact_lesions,
        "parse_error": parsed.get("parse_error"),
        "raw_text": str(parsed.get("raw_text", ""))[:360] if parsed.get("raw_text") else "",
    }


def _build_failure_cases(predictions_csv: Path, scores_csv: Path, max_cases: int) -> list[dict]:
    pred = pd.read_csv(predictions_csv)
    scores = pd.read_csv(scores_csv)
    df = pred.merge(scores, on="uid", how="left")
    sort_cols = [c for c in ["delta_candidate_minus_baseline", "candidate_abnormal_f1", "baseline_abnormal_f1"] if c in df.columns]
    if sort_cols:
        ascending = [True] * len(sort_cols)
        df = df.sort_values(sort_cols, ascending=ascending)
    rows = []
    for _, row in df.head(max_cases).iterrows():
        rows.append({
            "uid": row.get("uid"),
            "gt_impression": str(row.get("gt_impression", ""))[:1200],
            "mesh": str(row.get("mesh", ""))[:800],
            "problems": str(row.get("problems", ""))[:800],
            "gt_positive_labels": _safe_json(row.get("gt_positive_labels_json")),
            "baseline_positive_labels": _safe_json(row.get("baseline_positive_labels_json")),
            "candidate_positive_labels": _safe_json(row.get("candidate_positive_labels_json")),
            "baseline_abnormal_f1": row.get("baseline_abnormal_f1"),
            "candidate_abnormal_f1": row.get("candidate_abnormal_f1"),
            "delta_candidate_minus_baseline": row.get("delta_candidate_minus_baseline"),
            "baseline_anatomy_proxy": row.get("baseline_anatomy_proxy"),
            "candidate_anatomy_proxy": row.get("candidate_anatomy_proxy"),
            "baseline_output": _compact_model_output(row.get("baseline_output_json")),
            "candidate_output": _compact_model_output(row.get("candidate_output_json")),
        })
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--critic_config", default="configs/models/qwen35_9b_critic.yaml")
    parser.add_argument("--predictions_csv", required=True)
    parser.add_argument("--scores_csv", required=True)
    parser.add_argument("--metric_summary_json", default=None)
    parser.add_argument("--style_profile_file", default=None)
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--max_cases", type=int, default=3)
    args = parser.parse_args()

    out_dir = ensure_dir(args.out_dir)
    current_style = _load_style(args.style_profile_file)
    metric_summary = {}
    if args.metric_summary_json and Path(args.metric_summary_json).exists():
        metric_summary = json.loads(Path(args.metric_summary_json).read_text(encoding="utf-8"))

    failure_cases = _build_failure_cases(Path(args.predictions_csv), Path(args.scores_csv), args.max_cases)
    critic_input = {
        "current_style_profile": current_style,
        "metric_summary": metric_summary,
        "failure_cases": failure_cases,
        "instruction": "Rewrite the STYLE_PROFILE so impression quality can improve without losing lesion localization ability.",
    }
    (Path(out_dir) / "critic_input.json").write_text(json.dumps(critic_input, indent=2, ensure_ascii=False), encoding="utf-8")

    cfg = load_yaml(args.critic_config)
    critic = build_critic(cfg)
    critique_bundle = [json.dumps({"failure_cases": failure_cases}, ensure_ascii=False)]
    revised_raw = critic.rewrite_style_profile(current_style, critique_bundle, metric_summary)
    revised = _extract_style_profile(revised_raw)

    (Path(out_dir) / "optimized_style_profile_raw.txt").write_text(str(revised_raw).strip() + "\n", encoding="utf-8")
    (Path(out_dir) / "optimized_style_profile.txt").write_text(revised + "\n", encoding="utf-8")
    report = {
        "critic_config": args.critic_config,
        "predictions_csv": args.predictions_csv,
        "scores_csv": args.scores_csv,
        "metric_summary_json": args.metric_summary_json,
        "style_profile_file": args.style_profile_file,
        "max_cases": args.max_cases,
        "optimized_style_profile_path": str(Path(out_dir) / "optimized_style_profile.txt"),
    }
    (Path(out_dir) / "critic_rewrite_summary.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False), flush=True)
    print("\n--- optimized style profile ---\n", flush=True)
    print(revised, flush=True)


if __name__ == "__main__":
    main()
