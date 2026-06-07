#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""Create a standalone HTML report for CXR-CLIP RAG vs No-RAG inference."""

from __future__ import annotations

import argparse
import base64
import html
import io
import json
import math
import re
import sys
from pathlib import Path
from typing import Any

import pandas as pd
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from vision_rag_cxr.utils.io import ensure_dir



CONDITION_KO = {
    "no_rag": "No-RAG: 검색 DB 없이 영상만 보고 생성",
    "vision_rag": "CXR-CLIP RAG: 비슷한 영상 사례를 검색해서 함께 보고 생성",
}

LABEL_KO = {
    "No Finding": "이상 소견 없음",
    "Enlarged Cardiomediastinum": "심장-종격동 음영 확장",
    "Cardiomegaly": "심비대",
    "Lung Lesion": "폐 병변/결절성 병변",
    "Lung Opacity": "폐 음영 증가",
    "Edema": "폐부종",
    "Consolidation": "폐 경화",
    "Pneumonia": "폐렴",
    "Atelectasis": "무기폐",
    "Pneumothorax": "기흉",
    "Pleural Effusion": "흉수",
    "Pleural Other": "기타 흉막 이상",
    "Fracture": "골절",
    "Support Devices": "의료기기/삽입물",
}

LABEL_DESC_KO = {
    "No Finding": "활성 이상 소견이 없다고 분류된 경우입니다. 실제 보고서가 완전히 정상이라는 뜻이라기보다, 이 14개 라벨 안에서 양성으로 잡힌 항목이 없다는 의미에 가깝습니다.",
    "Enlarged Cardiomediastinum": "심장과 종격동을 합친 중앙 흉부 음영이 넓어 보이는 소견입니다. 심비대와 겹칠 수 있지만 더 포괄적인 라벨입니다.",
    "Cardiomegaly": "심장 크기가 커 보이는 소견입니다. 흉부 X-ray에서 심장 음영이 커진 경우를 가리킵니다.",
    "Lung Lesion": "결절, 종괴, cavitary lesion처럼 비교적 국소적인 폐 병변을 뜻합니다. 단순히 흐릿한 음영 전체를 말하는 Lung Opacity보다 더 국소적인 개념입니다.",
    "Lung Opacity": "폐 안에 정상보다 하얗게 보이는 음영 증가를 넓게 잡은 라벨입니다. 침윤, 섬유화, 흉터, 염증성 변화 등이 여기에 걸릴 수 있습니다.",
    "Edema": "폐부종입니다. 심부전 등으로 폐혈관/간질에 수분이 차서 뿌옇게 보이는 소견을 말합니다.",
    "Consolidation": "폐포가 공기 대신 액체/염증/분비물 등으로 차서 진하게 하얗게 보이는 폐 경화 소견입니다.",
    "Pneumonia": "폐렴입니다. 보고서에서 pneumonia 또는 감염성 침윤을 시사할 때 잡히는 라벨입니다.",
    "Atelectasis": "무기폐입니다. 폐 일부가 덜 펴지거나 접힌 상태로, 선상/판상 음영으로 표현되는 경우가 많습니다.",
    "Pneumothorax": "기흉입니다. 흉막강에 공기가 차서 폐가 일부 눌리는 소견입니다.",
    "Pleural Effusion": "흉수입니다. 폐 바깥 흉막강에 물이 차는 소견입니다.",
    "Pleural Other": "흉수 외의 흉막 이상입니다. 흉막 비후, 흉막 석회화, pleural scarring 등이 여기에 포함될 수 있습니다.",
    "Fracture": "갈비뼈 등 흉부 골절 소견입니다.",
    "Support Devices": "튜브, 중심정맥관, pacemaker, sternotomy wire, 삽입물 등 의료기기나 수술 후 구조물을 뜻합니다. 병변이라기보다 영상에 보이는 장치 라벨입니다.",
}

METRIC_KO = {
    "micro_precision": ("micro-precision", "전체 라벨을 한꺼번에 모아 봤을 때, 모델이 양성이라고 말한 것 중 맞은 비율"),
    "micro_recall": ("micro-recall", "전체 라벨을 한꺼번에 모아 봤을 때, 실제 양성 라벨 중 모델이 찾아낸 비율"),
    "micro_f1": ("micro-F1", "micro-precision과 micro-recall의 조화평균입니다. 전체 라벨 기준 종합 점수로 보면 됩니다."),
    "macro_precision": ("macro-precision", "라벨별 precision을 각각 계산한 뒤 평균낸 값입니다. 드문 라벨도 같은 비중으로 들어갑니다."),
    "macro_recall": ("macro-recall", "라벨별 recall을 각각 계산한 뒤 평균낸 값입니다. 드문 라벨도 같은 비중으로 들어갑니다."),
    "macro_f1": ("macro-F1", "라벨별 F1을 평균낸 값입니다. support가 작은 라벨의 영향을 많이 받습니다."),
    "subset_accuracy": ("subset accuracy", "한 케이스의 14개 라벨 전체 조합이 모두 정확히 맞은 비율입니다. 매우 엄격한 지표입니다."),
    "labelwise_accuracy": ("labelwise accuracy", "모든 케이스 x 모든 라벨 칸을 기준으로 맞은 비율입니다. 음성 라벨이 많으면 높게 나올 수 있습니다."),
    "hamming_loss": ("hamming loss", "모든 케이스 x 모든 라벨 칸 중 틀린 비율입니다. 낮을수록 좋습니다."),
    "mean_abnormal_f1": ("mean abnormal-F1", "No Finding을 제외한 abnormal 라벨 기준으로 케이스별 F1을 계산한 뒤 평균낸 값입니다."),
}

def esc(value: Any) -> str:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return ""
    return html.escape(str(value), quote=True)


def short(value: Any, n: int = 420) -> str:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return ""
    text = str(value).strip()
    return text if len(text) <= n else text[:n].rstrip() + " ..."


def strip_fence(value: Any) -> str:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return ""
    text = str(value).strip()
    text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\s*```$", "", text)
    return text.strip()


def parse_jsonish(value: Any) -> Any:
    text = strip_fence(value)
    if not text:
        return None
    try:
        return json.loads(text)
    except Exception:
        start, end = text.find("{"), text.rfind("}")
        if 0 <= start < end:
            try:
                return json.loads(text[start : end + 1])
            except Exception:
                return None
    return None


def parse_listish(value: Any) -> list[Any]:
    if isinstance(value, list):
        return value
    parsed = parse_jsonish(value)
    if isinstance(parsed, list):
        return parsed
    text = "" if value is None or (isinstance(value, float) and pd.isna(value)) else str(value).strip()
    if not text:
        return []
    try:
        parsed = json.loads(text)
        return parsed if isinstance(parsed, list) else []
    except Exception:
        return []


def labels_html(value: Any) -> str:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return '<span class="badge gray">활성 라벨 없음</span>'
    labels = [x for x in str(value).split("|") if x and x.lower() != "nan"]
    if not labels:
        return '<span class="badge gray">활성 라벨 없음</span>'
    return "".join(label_badge(label) for label in labels)


def label_badge(label: str) -> str:
    ko = LABEL_KO.get(label, label)
    desc = LABEL_DESC_KO.get(label, "")
    return (
        f'<span class="badge" title="{esc(desc)}">'
        f'<span class="badge-ko">{esc(ko)}</span>'
        f'<span class="badge-en">{esc(label)}</span>'
        "</span>"
    )


def label_display(label: Any) -> str:
    label_text = "" if label is None or (isinstance(label, float) and pd.isna(label)) else str(label)
    ko = LABEL_KO.get(label_text, label_text)
    return f"{ko} ({label_text})" if ko != label_text else label_text


def gt_labels_from_json(value: Any) -> str:
    parsed = parse_jsonish(value)
    if not isinstance(parsed, dict):
        return ""
    return "|".join(k for k, v in parsed.items() if int(v or 0) == 1)


def prediction_digest(row: pd.Series) -> tuple[str, str, str]:
    parsed = parse_jsonish(row.get("parsed_output"))
    if not isinstance(parsed, dict):
        parsed = parse_jsonish(row.get("raw_output"))
    if isinstance(parsed, dict):
        impression = str(parsed.get("impression") or parsed.get("global_impression_optional") or "").strip()
        findings = parsed.get("mentioned_findings") or parsed.get("findings") or []
        if isinstance(findings, list):
            finding_text = ", ".join(str(x) for x in findings[:10])
        else:
            finding_text = str(findings)
        raw_text = str(parsed.get("raw_text") or "").strip()
        main = impression or raw_text or strip_fence(row.get("raw_output"))
        return main, finding_text, raw_text
    raw = strip_fence(row.get("raw_output"))
    return raw, "", raw


def resize_data_uri(path: Any, width: int = 360, quality: int = 82) -> str:
    if path is None or (isinstance(path, float) and pd.isna(path)):
        return ""
    p = Path(str(path))
    if not p.exists():
        return ""
    with Image.open(p) as img:
        img = img.convert("RGB")
        if img.width > width:
            height = max(1, int(img.height * width / img.width))
            img = img.resize((width, height), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=quality, optimize=True)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def metric_table(metrics: pd.DataFrame) -> str:
    wanted = [
        "micro_precision",
        "micro_recall",
        "micro_f1",
        "macro_precision",
        "macro_recall",
        "macro_f1",
        "subset_accuracy",
        "labelwise_accuracy",
        "hamming_loss",
        "mean_abnormal_f1",
    ]
    rows = []
    by_cond = {row["condition"]: row for _, row in metrics.iterrows()}
    no = by_cond.get("no_rag")
    rag = by_cond.get("vision_rag")
    for key in wanted:
        n = float(no[key]) if no is not None and key in no else math.nan
        r = float(rag[key]) if rag is not None and key in rag else math.nan
        delta = r - n if not math.isnan(n) and not math.isnan(r) else math.nan
        name, desc = METRIC_KO.get(key, (key, ""))
        rows.append(
            "<tr>"
            f"<td><b>{esc(name)}</b><div class='metric-code'>{esc(key)}</div><div class='metric-desc'>{esc(desc)}</div></td>"
            f"<td>{n:.4f}</td><td>{r:.4f}</td><td class='{delta_class(delta)}'>{delta:+.4f}</td>"
            "</tr>"
        )
    return f"""
    <table class="metrics">
      <thead><tr><th>지표</th><th>No-RAG</th><th>CXR-CLIP RAG</th><th>변화량</th></tr></thead>
      <tbody>{''.join(rows)}</tbody>
    </table>
    """


def metric_glossary_html() -> str:
    rows = []
    for key, (name, desc) in METRIC_KO.items():
        rows.append(f"<tr><td><b>{esc(name)}</b><div class='metric-code'>{esc(key)}</div></td><td>{esc(desc)}</td></tr>")
    return f"""
    <section class="panel">
      <h2>지표 읽는 법</h2>
      <p class="help-text">쉽게 말하면 precision은 모델이 말한 소견이 얼마나 맞는지, recall은 실제 소견을 얼마나 놓치지 않았는지, F1은 둘의 균형입니다.</p>
      <div class="table-wrap low"><table class="glossary"><thead><tr><th>지표</th><th>의미</th></tr></thead><tbody>{''.join(rows)}</tbody></table></div>
    </section>
    """


def label_glossary_html() -> str:
    rows = []
    for label, ko in LABEL_KO.items():
        rows.append(
            "<tr>"
            f"<td>{label_badge(label)}</td>"
            f"<td>{esc(ko)}</td>"
            f"<td>{esc(LABEL_DESC_KO.get(label, ''))}</td>"
            "</tr>"
        )
    return f"""
    <section class="panel">
      <h2>라벨 뜻 정리</h2>
      <p class="help-text">이번 평가는 CheXbert/CheXpert 계열의 14개 흉부 X-ray 라벨을 기준으로 합니다. 표와 카드에 보이는 라벨은 아래 의미로 읽으면 됩니다.</p>
      <div class="table-wrap low"><table class="glossary"><thead><tr><th>라벨</th><th>한국어</th><th>설명</th></tr></thead><tbody>{''.join(rows)}</tbody></table></div>
    </section>
    """


def plain_korean_summary(micro_delta: float, mean_delta: float, paired_summary: dict[str, Any]) -> str:
    return f"""
    <section class="panel note">
      <h2>한 문장 해석</h2>
      <p><b>CXR-CLIP RAG를 넣으면 전체 라벨 기준 micro-F1은 {micro_delta:+.4f}, abnormal-F1 평균은 {mean_delta:+.4f} 좋아졌습니다.</b></p>
      <p>다만 이것은 생성된 impression을 keyword_fallback labeler로 다시 라벨링한 내부 비교입니다. 즉, 실제 임상의 판독 평가라기보다는 같은 평가 기준에서 RAG와 no-RAG를 공정하게 나란히 비교한 결과입니다.</p>
      <p>paired 기준으로는 좋아진 케이스 {paired_summary['improved_count']}개, 동일 {paired_summary['same_count']}개, 나빠진 케이스 {paired_summary['worse_count']}개입니다.</p>
    </section>
    """


def delta_class(value: float) -> str:
    if math.isnan(value) or value == 0:
        return "neutral"
    return "pos" if value > 0 else "neg"


def card(title: str, value: str, subtitle: str = "") -> str:
    return f"""
    <article class="card">
      <div class="card-title">{esc(title)}</div>
      <div class="card-value">{esc(value)}</div>
      <div class="card-sub">{esc(subtitle)}</div>
    </article>
    """


def parse_success(df: pd.DataFrame, condition: str) -> float:
    group = df[df["condition"] == condition]
    if group.empty or "parse_error" not in group.columns:
        return 0.0
    return float((group["parse_error"].fillna("").astype(str).str.len() == 0).mean())


def condition_cards(preds: pd.DataFrame, metrics: pd.DataFrame) -> str:
    pieces = []
    for condition, title in [("no_rag", "No-RAG"), ("vision_rag", "CXR-CLIP RAG")]:
        group = preds[preds["condition"] == condition]
        met = metrics[metrics["condition"] == condition]
        mean_k = float(met["mean_retrieved_k"].iloc[0]) if len(met) and "mean_retrieved_k" in met else 0.0
        micro_f1 = float(met["micro_f1"].iloc[0]) if len(met) else 0.0
        pieces.append(
            card(
                title,
                f"{len(group):,}개 결과",
                f"{group['uid'].nunique():,} UID | micro-F1 {micro_f1:.4f} | 파싱 성공 {parse_success(preds, condition)*100:.1f}% | 평균 검색 k {mean_k:.1f} | {CONDITION_KO.get(condition, condition)}",
            )
        )
    return "".join(pieces)


def abnormal_micro_from_labelwise(labelwise: pd.DataFrame) -> str:
    if labelwise.empty:
        return ""
    rows = []
    for condition in ["no_rag", "vision_rag"]:
        group = labelwise[(labelwise["condition"] == condition) & (labelwise["label"] != "No Finding")]
        tp = float(group["tp"].sum())
        fp = float(group["fp"].sum())
        fn = float(group["fn"].sum())
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        rows.append(
            f"<tr><td>{esc(CONDITION_KO.get(condition, condition))}</td><td>{precision:.4f}</td><td>{recall:.4f}</td><td>{f1:.4f}</td><td>{int(tp)}</td><td>{int(fp)}</td><td>{int(fn)}</td></tr>"
        )
    return f"""
    <table class="metrics compact">
      <thead><tr><th>조건</th><th>병변 라벨 precision</th><th>병변 라벨 recall</th><th>병변 라벨 F1</th><th>TP</th><th>FP</th><th>FN</th></tr></thead>
      <tbody>{''.join(rows)}</tbody>
    </table>
    """


def label_delta_table(label_delta: pd.DataFrame, n: int = 8) -> str:
    if label_delta.empty:
        return ""
    cols = ["label", "support_no_rag", "f1_no_rag", "f1_vision_rag", "delta_f1", "recall_no_rag", "recall_vision_rag"]
    available = [c for c in cols if c in label_delta.columns]

    def render(title: str, frame: pd.DataFrame) -> str:
        rows = []
        for _, row in frame.iterrows():
            rows.append(
                "<tr>"
                f"<td>{esc(label_display(row.get('label')))}</td>"
                f"<td>{int(float(row.get('support_no_rag', 0)))}</td>"
                f"<td>{float(row.get('f1_no_rag', 0)):.4f}</td>"
                f"<td>{float(row.get('f1_vision_rag', 0)):.4f}</td>"
                f"<td class='{delta_class(float(row.get('delta_f1', 0)))}'>{float(row.get('delta_f1', 0)):+.4f}</td>"
                f"<td>{float(row.get('recall_no_rag', 0)):.4f}</td>"
                f"<td>{float(row.get('recall_vision_rag', 0)):.4f}</td>"
                "</tr>"
            )
        return f"""
        <section class="subpanel">
          <h3>{esc(title)}</h3>
          <table class="metrics compact">
            <thead><tr><th>라벨</th><th>정답 수</th><th>No-RAG F1</th><th>RAG F1</th><th>변화량</th><th>No-RAG recall</th><th>RAG recall</th></tr></thead>
            <tbody>{''.join(rows)}</tbody>
          </table>
        </section>
        """

    supported = label_delta[label_delta[available].notna().any(axis=1)].copy()
    gains = supported.sort_values("delta_f1", ascending=False).head(n)
    losses = supported.sort_values("delta_f1", ascending=True).head(n)
    return f"<div class='two-col'>{render('좋아진 라벨', gains)}{render('나빠진/개선이 작은 라벨', losses)}</div>"


def image_pair_html(uid: str, lookup: dict[str, pd.Series], width: int, title: str) -> str:
    if uid not in lookup:
        return f"<div class='image-block missing'><h4>{esc(title)} UID {esc(uid)}</h4><p>이미지 메타데이터 없음</p></div>"
    row = lookup[uid]
    frontal = resize_data_uri(row.get("frontal_path"), width=width)
    lateral = resize_data_uri(row.get("lateral_path"), width=width)
    imgs = []
    if frontal:
        imgs.append(f"<figure><img src='{frontal}' loading='lazy'><figcaption>정면(frontal)</figcaption></figure>")
    if lateral:
        imgs.append(f"<figure><img src='{lateral}' loading='lazy'><figcaption>측면(lateral)</figcaption></figure>")
    if not imgs:
        imgs.append("<p>이미지 없음</p>")
    return f"""
    <div class="image-block">
      <h4>{esc(title)} UID {esc(uid)}</h4>
      <div class="mini-images">{''.join(imgs)}</div>
    </div>
    """


def support_html(retrieved: list[Any], lookup: dict[str, pd.Series], width: int, max_support: int = 3) -> str:
    blocks = []
    for rank, uid in enumerate(retrieved[:max_support], start=1):
        sid = str(uid)
        if sid not in lookup:
            continue
        row = lookup[sid]
        block = image_pair_html(sid, lookup, width, f"검색 사례 #{rank}")
        labels = gt_labels_from_json(row.get("chexbert_labels_binary"))
        blocks.append(
            f"""
            <article class="support-card">
              {block}
              <div class="support-text">
                <div>{labels_html(labels)}</div>
                <p><b>판독문:</b> {esc(short(row.get('impression'), 220))}</p>
              </div>
            </article>
            """
        )
    return "".join(blocks) or "<p class='muted'>검색된 support 이미지를 찾을 수 없습니다.</p>"


def select_cases(cases: pd.DataFrame, max_cases: int) -> pd.DataFrame:
    if cases.empty:
        return cases
    gain_n = max(1, max_cases // 2)
    loss_n = max(1, max_cases // 3)
    same_n = max(0, max_cases - gain_n - loss_n)
    pieces = [
        cases[cases["delta_abnormal_f1"] > 0].sort_values("delta_abnormal_f1", ascending=False).head(gain_n),
        cases[cases["delta_abnormal_f1"] < 0].sort_values("delta_abnormal_f1", ascending=True).head(loss_n),
    ]
    if same_n:
        same = cases[cases["delta_abnormal_f1"] == 0].copy()
        same["has_gt"] = same["gt_positive_labels"].fillna("").astype(str).str.len() > 0
        pieces.append(same.sort_values(["has_gt", "uid"], ascending=[False, True]).head(same_n))
    selected = pd.concat(pieces, ignore_index=True)
    selected = selected.drop_duplicates("uid", keep="first").head(max_cases)
    return selected


def case_cards(
    selected: pd.DataFrame,
    pred_by_uid: dict[str, dict[str, pd.Series]],
    image_lookup: dict[str, pd.Series],
    query_width: int,
    support_width: int,
) -> str:
    cards = []
    for _, case in selected.iterrows():
        uid = str(case["uid"])
        pair = pred_by_uid.get(uid, {})
        no = pair.get("no_rag")
        rag = pair.get("vision_rag")
        no_main, no_find, _ = prediction_digest(no) if no is not None else ("", "", "")
        rag_main, rag_find, _ = prediction_digest(rag) if rag is not None else ("", "", "")
        retrieved = parse_listish(rag.get("retrieved_uids") if rag is not None else "[]")
        delta = float(case.get("delta_abnormal_f1", 0.0))
        cards.append(
            f"""
            <section class="case-card" data-uid="{esc(uid)}" data-delta="{delta:.4f}">
              <div class="case-head">
                <h3>UID {esc(uid)}</h3>
                <span class="{delta_class(delta)}">abnormal-F1 변화 {delta:+.4f}</span>
              </div>
              <div class="case-grid">
                <div>
                  {image_pair_html(uid, image_lookup, query_width, "Query 영상")}
                  <div class="gt-box">
                    <h4>정답 라벨/정답 impression</h4>
                    <div>{labels_html(case.get('gt_positive_labels'))}</div>
                    <p>{esc(short(no.get('gt_impression') if no is not None else '', 420))}</p>
                  </div>
                </div>
                <div class="prediction-col">
                  <h4>No-RAG 생성 결과</h4>
                  <div>{labels_html(case.get('no_rag_pred_positive_labels'))}</div>
                  <p class="pred">{esc(short(no_main, 700))}</p>
                  <p class="muted">{esc(short(no_find, 280))}</p>
                </div>
                <div class="prediction-col">
                  <h4>CXR-CLIP RAG 생성 결과</h4>
                  <div>{labels_html(case.get('vision_rag_pred_positive_labels'))}</div>
                  <p class="pred">{esc(short(rag_main, 700))}</p>
                  <p class="muted">{esc(short(rag_find, 280))}</p>
                  <p class="retrieved">검색된 UID: {esc(retrieved)}</p>
                </div>
              </div>
              <details>
                <summary>검색된 support 이미지 보기</summary>
                <div class="support-grid">{support_html(retrieved, image_lookup, support_width)}</div>
              </details>
            </section>
            """
        )
    return "".join(cards)


def paired_rows(cases: pd.DataFrame, pred_by_uid: dict[str, dict[str, pd.Series]], max_rows: int) -> str:
    rows = []
    show = cases.sort_values(["delta_abnormal_f1", "uid"], ascending=[False, True]).head(max_rows)
    for _, case in show.iterrows():
        uid = str(case["uid"])
        pair = pred_by_uid.get(uid, {})
        no = pair.get("no_rag")
        rag = pair.get("vision_rag")
        no_main, _, _ = prediction_digest(no) if no is not None else ("", "", "")
        rag_main, _, _ = prediction_digest(rag) if rag is not None else ("", "", "")
        delta = float(case.get("delta_abnormal_f1", 0.0))
        rows.append(
            f"""
            <tr data-uid="{esc(uid)}" data-result="{delta_class(delta)}">
              <td class="uid">{esc(uid)}</td>
              <td class="{delta_class(delta)}">{delta:+.4f}</td>
              <td>{labels_html(case.get('gt_positive_labels'))}</td>
              <td>{labels_html(case.get('no_rag_pred_positive_labels'))}<p>{esc(short(no_main, 260))}</p></td>
              <td>{labels_html(case.get('vision_rag_pred_positive_labels'))}<p>{esc(short(rag_main, 260))}</p></td>
              <td><code>{esc(case.get('retrieved_uids'))}</code></td>
            </tr>
            """
        )
    return f"""
    <div class="table-wrap">
      <table class="paired">
        <thead><tr><th>UID</th><th>변화량</th><th>정답 라벨</th><th>No-RAG 결과</th><th>CXR-CLIP RAG 결과</th><th>검색된 UID</th></tr></thead>
        <tbody>{''.join(rows)}</tbody>
      </table>
    </div>
    """


def css() -> str:
    return """
    :root {
      --bg:#f5f7fb; --paper:#ffffff; --ink:#182230; --muted:#667085; --line:#d9e1ec;
      --blue:#175cd3; --green:#067647; --red:#b42318; --amber:#b54708; --soft:#f8fafc;
    }
    * { box-sizing:border-box; }
    body { margin:0; background:var(--bg); color:var(--ink); font-family:Inter, ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; }
    header { position:sticky; top:0; z-index:10; background:rgba(255,255,255,.96); border-bottom:1px solid var(--line); padding:18px 26px; }
    h1 { margin:0; font-size:24px; letter-spacing:0; }
    h2 { margin:0 0 12px; font-size:20px; }
    h3 { margin:0 0 10px; font-size:17px; }
    h4 { margin:0 0 8px; font-size:13px; color:#344054; }
    main { padding:22px 26px 54px; }
    code { word-break:break-all; white-space:normal; color:#475467; }
    .topline { color:var(--muted); margin-top:6px; font-size:13px; }
    .controls { display:flex; flex-wrap:wrap; gap:10px; margin-top:14px; align-items:center; }
    input, select { padding:9px 10px; border:1px solid var(--line); border-radius:6px; background:white; font-size:14px; }
    input { width:300px; max-width:100%; }
    .grid { display:grid; grid-template-columns:repeat(auto-fit, minmax(250px, 1fr)); gap:14px; margin-bottom:18px; }
    .card, .panel, .case-card, .subpanel { background:var(--paper); border:1px solid var(--line); border-radius:8px; }
    .card { padding:15px; }
    .card-title { font-size:13px; color:var(--muted); font-weight:700; text-transform:uppercase; }
    .card-value { margin-top:8px; font-size:28px; font-weight:800; }
    .card-sub { margin-top:6px; color:var(--muted); font-size:13px; line-height:1.35; }
    .panel { margin:18px 0; padding:16px; }
    .note { background:#fff8e6; border:1px solid #f1d28a; color:#5c4200; padding:12px 14px; border-radius:8px; line-height:1.45; }
    .two-col { display:grid; grid-template-columns:repeat(auto-fit, minmax(360px, 1fr)); gap:14px; }
    .subpanel { padding:14px; overflow:auto; }
    .table-wrap { overflow:auto; max-height:720px; border:1px solid var(--line); border-radius:8px; }
    table { border-collapse:separate; border-spacing:0; width:100%; min-width:860px; font-size:13px; }
    th { position:sticky; top:0; z-index:2; background:#eef3fa; color:#344054; text-align:left; padding:10px; border-bottom:1px solid var(--line); }
    td { vertical-align:top; padding:10px; border-bottom:1px solid #edf1f6; line-height:1.35; }
    tr:hover td { background:#fafcff; }
    .metrics { min-width:680px; }
    .metrics.compact { min-width:620px; }
    .uid { font-weight:800; color:#0f376f; }
    .pos { color:var(--green); font-weight:800; }
    .neg { color:var(--red); font-weight:800; }
    .neutral { color:var(--muted); font-weight:700; }
    .badge { display:inline-flex; flex-direction:column; gap:1px; margin:0 4px 4px 0; padding:4px 8px; border-radius:8px; background:#e7f0ff; color:#174ea6; font-size:12px; vertical-align:top; }
    .badge.gray { display:inline-block; background:#eef1f5; color:#475467; }
    .badge-ko { font-weight:800; line-height:1.15; }
    .badge-en { color:#475467; font-size:10px; line-height:1.1; }
    .metric-code { color:#667085; font-size:11px; margin-top:2px; }
    .metric-desc, .help-text { color:#475467; font-size:12px; line-height:1.45; margin-top:5px; }
    .glossary { min-width:760px; }
    .table-wrap.low { max-height:460px; }
    .muted, .retrieved { color:var(--muted); font-size:12px; }
    .case-card { margin:16px 0; padding:16px; }
    .case-head { display:flex; justify-content:space-between; gap:14px; align-items:baseline; border-bottom:1px solid var(--line); padding-bottom:10px; margin-bottom:12px; }
    .case-grid { display:grid; grid-template-columns:minmax(260px, 390px) 1fr 1fr; gap:14px; align-items:start; }
    .image-block { background:var(--soft); border:1px solid #e5eaf2; border-radius:8px; padding:10px; }
    .mini-images { display:grid; grid-template-columns:repeat(auto-fit, minmax(120px, 1fr)); gap:8px; }
    figure { margin:0; }
    img { width:100%; display:block; border-radius:6px; border:1px solid #d7dee9; background:#111827; }
    figcaption { color:var(--muted); font-size:11px; margin-top:4px; }
    .gt-box, .prediction-col { border:1px solid #e5eaf2; border-radius:8px; background:#fbfcfe; padding:11px; }
    .pred { font-weight:650; line-height:1.45; }
    details { margin-top:12px; }
    summary { cursor:pointer; color:var(--blue); font-weight:800; }
    .support-grid { display:grid; grid-template-columns:repeat(auto-fit, minmax(240px, 1fr)); gap:12px; margin-top:12px; }
    .support-card { border:1px solid #e5eaf2; background:#fbfcfe; border-radius:8px; padding:10px; }
    .support-text { margin-top:8px; font-size:12px; color:#344054; }
    .hidden { display:none !important; }
    @media (max-width: 980px) { .case-grid { grid-template-columns:1fr; } header { position:static; } }
    """


def js() -> str:
    return """
    const q = document.getElementById('uidSearch');
    const filter = document.getElementById('resultFilter');
    function applyFilters() {
      const needle = q.value.trim().toLowerCase();
      const mode = filter.value;
      document.querySelectorAll('tr[data-uid], section.case-card[data-uid]').forEach(el => {
        const uidOk = !needle || (el.dataset.uid || '').toLowerCase().includes(needle);
        const result = el.dataset.result || (Number(el.dataset.delta || 0) > 0 ? 'pos' : Number(el.dataset.delta || 0) < 0 ? 'neg' : 'neutral');
        const resultOk = mode === 'all' || result === mode;
        el.classList.toggle('hidden', !(uidOk && resultOk));
      });
    }
    q.addEventListener('input', applyFilters);
    filter.addEventListener('change', applyFilters);
    """


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions", default="outputs/cxrclip_textgrad_rag_vs_no_rag_real_full/final_rag_vs_no_rag/predictions.csv")
    parser.add_argument("--comparison_dir", default="outputs/cxrclip_textgrad_rag_vs_no_rag_real_full/final_rag_vs_no_rag/comparison")
    parser.add_argument("--split_csv", default="outputs/cxrclip_precomputed/split_seed_0.csv")
    parser.add_argument("--out_html", default="outputs/cxrclip_textgrad_rag_vs_no_rag_real_full/html/cxrclip_rag_vs_no_rag_embedded_report.html")
    parser.add_argument("--max_image_cases", type=int, default=48)
    parser.add_argument("--max_table_pairs", type=int, default=500)
    parser.add_argument("--query_image_width", type=int, default=360)
    parser.add_argument("--support_image_width", type=int, default=220)
    args = parser.parse_args()

    pred_path = Path(args.predictions)
    comparison_dir = Path(args.comparison_dir)
    split_csv = Path(args.split_csv)
    out_html = Path(args.out_html)
    ensure_dir(out_html.parent)

    preds = pd.read_csv(pred_path)
    preds["uid"] = preds["uid"].astype(str)
    metrics = pd.read_csv(comparison_dir / "metrics_by_condition.csv")
    cases = pd.read_csv(comparison_dir / "case_level_changes.csv")
    cases["uid"] = cases["uid"].astype(str)
    paired_summary = json.loads((comparison_dir / "comparison_summary.json").read_text(encoding="utf-8"))["paired_summary"]
    label_delta = pd.read_csv(comparison_dir / "labelwise_delta.csv")
    labelwise = pd.read_csv(comparison_dir / "labelwise_metrics.csv")
    split = pd.read_csv(split_csv)
    split["uid"] = split["uid"].astype(str)
    image_lookup = {str(row["uid"]): row for _, row in split.iterrows()}

    pred_by_uid: dict[str, dict[str, pd.Series]] = {}
    for _, row in preds.iterrows():
        pred_by_uid.setdefault(str(row["uid"]), {})[str(row["condition"])] = row

    selected = select_cases(cases, args.max_image_cases)
    no = metrics[metrics["condition"] == "no_rag"].iloc[0]
    rag = metrics[metrics["condition"] == "vision_rag"].iloc[0]
    micro_delta = float(rag["micro_f1"] - no["micro_f1"])
    mean_delta = float(paired_summary["mean_delta_abnormal_f1"])

    body = [
        "<!doctype html><html lang='ko'><head><meta charset='utf-8'>",
        "<meta name='viewport' content='width=device-width, initial-scale=1'>",
        "<title>CXR-CLIP RAG vs No-RAG 한국어 해석 리포트</title>",
        f"<style>{css()}</style></head><body>",
        "<header>",
        "<h1>CXR-CLIP RAG vs No-RAG 전체 inference 한국어 리포트</h1>",
        f"<div class='topline'>결과 파일: <code>{esc(pred_path)}</code></div>",
        "<div class='controls'>",
        "<input id='uidSearch' placeholder='UID로 검색'>",
        "<select id='resultFilter'><option value='all'>전체 paired 결과</option><option value='pos'>RAG가 좋아진 케이스</option><option value='neutral'>동일한 케이스</option><option value='neg'>RAG가 나빠진 케이스</option></select>",
        "</div></header><main>",
        "<section class='grid'>",
        card("전체 paired UID", f"{int(paired_summary['n_pairs']):,}", "500 UID x no-RAG/RAG = 1000개 생성 결과"),
        card("micro-F1 변화", f"{micro_delta:+.4f}", f"no-RAG {float(no['micro_f1']):.4f} -> RAG {float(rag['micro_f1']):.4f}"),
        card("평균 abnormal-F1 변화", f"{mean_delta:+.4f}", f"좋아짐 {paired_summary['improved_count']} | 동일 {paired_summary['same_count']} | 나빠짐 {paired_summary['worse_count']}"),
        condition_cards(preds, metrics),
        "</section>",
        plain_korean_summary(micro_delta, mean_delta, paired_summary),
        metric_glossary_html(),
        label_glossary_html(),
        "<section class='panel'><h2>전체 성능 지표</h2>",
        metric_table(metrics),
        "</section>",
        "<section class='panel'><h2>병변 라벨만 따로 본 성능</h2><p class='help-text'>여기서는 No Finding을 제외하고, 실제 병변/소견 라벨만 모아서 계산합니다. 병변을 더 정확히 말했는지 보는 데 더 직접적인 표입니다.</p>",
        abnormal_micro_from_labelwise(labelwise),
        "</section>",
        "<section class='panel'><h2>라벨별 성능 변화</h2>",
        label_delta_table(label_delta),
        "</section>",
        "<section class='panel'><h2>전체 paired inference 결과</h2><p class='help-text'>각 UID마다 No-RAG와 CXR-CLIP RAG 생성 결과를 나란히 보여줍니다. 변화량은 RAG abnormal-F1 minus No-RAG abnormal-F1입니다.</p>",
        paired_rows(cases, pred_by_uid, args.max_table_pairs),
        "</section>",
        f"<section class='panel'><h2>이미지 임베딩 케이스 리뷰</h2><p class='muted'>{len(selected)}개 선택 케이스: 좋아진 케이스, 나빠진 케이스, 동일 케이스를 섞어서 보여줍니다. Query 영상과 검색된 support 영상이 HTML 안에 base64로 들어 있습니다.</p>",
        case_cards(selected, pred_by_uid, image_lookup, args.query_image_width, args.support_image_width),
        "</section>",
        "</main>",
        f"<script>{js()}</script>",
        "</body></html>",
    ]
    out_html.write_text("\n".join(body), encoding="utf-8")
    print(f"saved: {out_html}", flush=True)
    print(f"selected_image_cases: {len(selected)}", flush=True)
    print(f"rows_in_table: {min(len(cases), args.max_table_pairs)}", flush=True)


if __name__ == "__main__":
    main()
