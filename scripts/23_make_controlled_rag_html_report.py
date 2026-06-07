#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""Make a readable HTML report for the controlled RAG experiment outputs."""

from __future__ import annotations

import argparse
import html
import json
import re
import sys
from pathlib import Path
from typing import Any

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from vision_rag_cxr.utils.io import ensure_dir


EXPERIMENT_ORDER = [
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


def shorten(value: Any, n: int = 900) -> str:
    text = "" if value is None or (isinstance(value, float) and pd.isna(value)) else str(value)
    text = text.strip()
    return text if len(text) <= n else text[:n].rstrip() + " ..."


def strip_fence(text: Any) -> str:
    value = "" if text is None or (isinstance(text, float) and pd.isna(text)) else str(text).strip()
    value = re.sub(r"^```(?:json)?\s*", "", value, flags=re.IGNORECASE)
    value = re.sub(r"\s*```$", "", value)
    return value.strip()


def parse_jsonish(text: Any) -> Any:
    value = strip_fence(text)
    if not value:
        return None
    try:
        return json.loads(value)
    except Exception:
        start = value.find("{")
        end = value.rfind("}")
        if 0 <= start < end:
            try:
                return json.loads(value[start : end + 1])
            except Exception:
                return None
    return None


def parse_listish(text: Any) -> list[Any]:
    parsed = parse_jsonish(text)
    return parsed if isinstance(parsed, list) else []


def label_badges(label_json: Any) -> str:
    labels = parse_jsonish(label_json)
    if not isinstance(labels, dict):
        return '<span class="muted">labels unavailable</span>'
    active = [key for key, value in labels.items() if int(value or 0) == 1]
    if not active:
        return '<span class="badge gray">No active labels</span>'
    return "".join(f'<span class="badge">{esc(label)}</span>' for label in active)


def prediction_digest(row: pd.Series) -> tuple[str, str]:
    parsed = parse_jsonish(row.get("parsed_output"))
    if parsed is None:
        parsed = parse_jsonish(row.get("raw_output"))

    if isinstance(parsed, dict):
        if "impression" in parsed:
            findings = parsed.get("mentioned_findings") or parsed.get("findings") or []
            if isinstance(findings, list):
                finding_text = ", ".join(str(x) for x in findings[:8])
            else:
                finding_text = str(findings)
            return str(parsed.get("impression", "")), finding_text
        lesions = parsed.get("lesions")
        if isinstance(lesions, list):
            chunks = []
            for lesion in lesions[:6]:
                if isinstance(lesion, dict):
                    label = lesion.get("label", "lesion")
                    anatomy = lesion.get("anatomy", "")
                    bbox = lesion.get("bbox", "")
                    chunks.append(f"{label} @ {anatomy} {bbox}")
                else:
                    chunks.append(str(lesion))
            global_text = str(parsed.get("global_impression_optional", ""))
            return "; ".join(chunks) or "No lesions returned", global_text

    raw = strip_fence(row.get("raw_output"))
    return shorten(raw, 500), ""


def load_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path)


def experiment_paths(run_root: Path) -> dict[str, Path]:
    return {
        name: run_root / "experiments" / name / "predictions.csv"
        for name in EXPERIMENT_ORDER
    }


def summarize_df(name: str, path: Path, df: pd.DataFrame) -> dict[str, Any]:
    if df.empty:
        return {"name": name, "path": str(path), "rows": 0, "uids": 0, "parse_success": None, "mean_k": None}
    parse_success = None
    if "parse_error" in df.columns:
        parse_success = float((df["parse_error"].fillna("").astype(str).str.len() == 0).mean())
    mean_k = None
    if "retrieved_uids" in df.columns:
        mean_k = float(df["retrieved_uids"].apply(lambda x: len(parse_listish(x))).mean())
    return {
        "name": name,
        "path": str(path),
        "rows": int(len(df)),
        "uids": int(df["uid"].nunique()) if "uid" in df.columns else 0,
        "parse_success": parse_success,
        "mean_k": mean_k,
    }


def card_html(summary: dict[str, Any]) -> str:
    parse = "n/a" if summary["parse_success"] is None else f"{summary['parse_success'] * 100:.1f}%"
    mean_k = "n/a" if summary["mean_k"] is None else f"{summary['mean_k']:.2f}"
    return f"""
    <article class="card">
      <h3>{esc(summary['name'])}</h3>
      <div class="metric"><b>{summary['rows']:,}</b><span>rows</span></div>
      <div class="mini">unique UID: {summary['uids']:,}</div>
      <div class="mini">parse success: {parse}</div>
      <div class="mini">mean retrieved k: {mean_k}</div>
      <code>{esc(summary['path'])}</code>
    </article>
    """


def sample_table(name: str, df: pd.DataFrame, max_rows: int) -> str:
    if df.empty:
        return f"<section><h2>{esc(name)}</h2><p class='muted'>No predictions found.</p></section>"
    show = df.head(max_rows).copy()
    rows = []
    for _, row in show.iterrows():
        main, sub = prediction_digest(row)
        retrieved = row.get("retrieved_uids", "[]")
        scores = row.get("retrieval_scores", "[]")
        gt_impression = row.get("gt_impression", "")
        raw = row.get("raw_output", "")
        rows.append(
            f"""
            <tr data-uid="{esc(row.get('uid'))}">
              <td class="uid">{esc(row.get('uid'))}</td>
              <td>{label_badges(row.get('gt_labels'))}</td>
              <td><div class="pred-main">{esc(main)}</div><div class="pred-sub">{esc(sub)}</div></td>
              <td><div class="retrieved">{esc(retrieved)}</div><div class="scores">{esc(shorten(scores, 260))}</div></td>
              <td>{esc(shorten(gt_impression, 420))}</td>
              <td><details><summary>raw</summary><pre>{esc(shorten(raw, 2500))}</pre></details></td>
            </tr>
            """
        )
    return f"""
    <section class="panel">
      <div class="section-head">
        <h2>{esc(name)}</h2>
        <span>{len(show):,} shown / {len(df):,} rows</span>
      </div>
      <div class="table-wrap">
        <table>
          <thead>
            <tr><th>UID</th><th>GT Labels</th><th>Prediction Digest</th><th>Retrieved</th><th>GT Impression</th><th>Raw</th></tr>
          </thead>
          <tbody>{''.join(rows)}</tbody>
        </table>
      </div>
    </section>
    """


def final_pair_table(df: pd.DataFrame, max_pairs: int) -> str:
    if df.empty or "condition" not in df.columns:
        return "<section class='panel'><h2>Final Paired Comparison</h2><p class='muted'>No final paired predictions found.</p></section>"
    pairs = []
    for uid, group in df.groupby("uid", sort=True):
        rows = {str(r["condition"]): r for _, r in group.iterrows()}
        if "no_rag" not in rows or "vision_rag" not in rows:
            continue
        pairs.append((uid, rows["no_rag"], rows["vision_rag"]))
        if len(pairs) >= max_pairs:
            break

    html_rows = []
    for uid, no_rag, rag in pairs:
        no_main, no_sub = prediction_digest(no_rag)
        rag_main, rag_sub = prediction_digest(rag)
        html_rows.append(
            f"""
            <tr data-uid="{esc(uid)}">
              <td class="uid">{esc(uid)}</td>
              <td>{label_badges(no_rag.get('gt_labels'))}</td>
              <td><div class="pred-main">{esc(no_main)}</div><div class="pred-sub">{esc(no_sub)}</div></td>
              <td><div class="pred-main">{esc(rag_main)}</div><div class="pred-sub">{esc(rag_sub)}</div>
                <div class="retrieved">retrieved: {esc(rag.get('retrieved_uids'))}</div></td>
              <td>{esc(shorten(no_rag.get('gt_impression'), 420))}</td>
            </tr>
            """
        )
    return f"""
    <section class="panel important">
      <div class="section-head">
        <h2>Final Paired Comparison</h2>
        <span>{len(pairs):,} shown / {df['uid'].nunique():,} UIDs</span>
      </div>
      <div class="table-wrap">
        <table>
          <thead><tr><th>UID</th><th>GT Labels</th><th>No RAG</th><th>Vision RAG</th><th>GT Impression</th></tr></thead>
          <tbody>{''.join(html_rows)}</tbody>
        </table>
      </div>
    </section>
    """


def css() -> str:
    return """
    :root { --bg:#f6f8fb; --ink:#17202a; --muted:#667085; --line:#d9e0ea; --blue:#1358b7; --green:#1f7a4d; --paper:#fff; }
    * { box-sizing:border-box; }
    body { margin:0; background:var(--bg); color:var(--ink); font-family:Inter, ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; }
    header { position:sticky; top:0; z-index:10; background:rgba(255,255,255,.96); border-bottom:1px solid var(--line); padding:18px 28px; }
    h1 { margin:0; font-size:24px; letter-spacing:0; }
    h2 { margin:0; font-size:20px; }
    h3 { margin:0 0 14px; font-size:15px; color:#0f376f; }
    .topline { color:var(--muted); margin-top:6px; font-size:13px; }
    .controls { display:flex; gap:10px; margin-top:14px; align-items:center; }
    input { width:360px; max-width:100%; padding:9px 11px; border:1px solid var(--line); border-radius:6px; font-size:14px; }
    main { padding:24px 28px 48px; }
    .grid { display:grid; grid-template-columns:repeat(auto-fit, minmax(260px, 1fr)); gap:14px; margin-bottom:20px; }
    .card, .panel { background:var(--paper); border:1px solid var(--line); border-radius:8px; }
    .card { padding:16px; }
    .metric { display:flex; align-items:baseline; gap:8px; margin-bottom:8px; }
    .metric b { font-size:28px; }
    .metric span, .mini { color:var(--muted); font-size:13px; }
    code { display:block; margin-top:12px; color:#475467; white-space:normal; word-break:break-all; font-size:12px; }
    .panel { margin:18px 0; overflow:hidden; }
    .panel.important { border-color:#9ec5fe; }
    .section-head { display:flex; justify-content:space-between; gap:20px; align-items:center; padding:15px 16px; border-bottom:1px solid var(--line); }
    .section-head span { color:var(--muted); font-size:13px; white-space:nowrap; }
    .table-wrap { overflow:auto; max-height:760px; }
    table { border-collapse:separate; border-spacing:0; width:100%; min-width:1120px; font-size:13px; }
    th { position:sticky; top:0; z-index:2; background:#f1f5fb; color:#344054; text-align:left; padding:10px; border-bottom:1px solid var(--line); }
    td { vertical-align:top; padding:10px; border-bottom:1px solid #edf1f6; }
    tr:hover td { background:#f9fbff; }
    .uid { font-weight:700; color:#0f376f; width:72px; }
    .badge { display:inline-block; margin:0 4px 4px 0; padding:3px 7px; border-radius:999px; background:#e7f0ff; color:#174ea6; font-size:12px; }
    .badge.gray { background:#eef1f5; color:#475467; }
    .pred-main { font-weight:650; line-height:1.38; max-width:420px; }
    .pred-sub, .retrieved, .scores, .muted { color:var(--muted); font-size:12px; margin-top:6px; line-height:1.35; }
    details summary { cursor:pointer; color:var(--blue); font-weight:650; }
    pre { white-space:pre-wrap; max-width:560px; background:#0f172a; color:#e5e7eb; padding:12px; border-radius:6px; line-height:1.35; }
    .note { background:#fff8e6; border:1px solid #f1d28a; padding:14px 16px; border-radius:8px; margin-bottom:18px; color:#5c4200; }
    .hidden { display:none; }
    """


def js() -> str:
    return """
    const input = document.getElementById('uidSearch');
    input.addEventListener('input', () => {
      const q = input.value.trim().toLowerCase();
      document.querySelectorAll('tbody tr').forEach(row => {
        const uid = (row.dataset.uid || '').toLowerCase();
        row.classList.toggle('hidden', q && !uid.includes(q));
      });
    });
    """


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run_root", default="outputs/mesh_problem_controlled_rag_5gpu")
    parser.add_argument("--out_html", default=None)
    parser.add_argument("--max_rows_per_experiment", type=int, default=120)
    parser.add_argument("--max_final_pairs", type=int, default=160)
    args = parser.parse_args()

    run_root = Path(args.run_root)
    out_html = Path(args.out_html) if args.out_html else run_root / "html_report" / "controlled_rag_report.html"
    ensure_dir(out_html.parent)

    paths = experiment_paths(run_root)
    dfs = {name: load_csv(path) for name, path in paths.items()}
    final_path = run_root / "final_rag_vs_no_rag" / "predictions.csv"
    final_df = load_csv(final_path)

    summaries = [summarize_df(name, paths[name], dfs[name]) for name in EXPERIMENT_ORDER]
    final_summary = summarize_df("final_rag_vs_no_rag", final_path, final_df)

    body = [
        "<!doctype html><html><head><meta charset='utf-8'>",
        "<meta name='viewport' content='width=device-width, initial-scale=1'>",
        "<title>Controlled Vision-RAG CXR Report</title>",
        f"<style>{css()}</style></head><body>",
        "<header><h1>Controlled Vision-RAG CXR Report</h1>",
        f"<div class='topline'>run root: <code>{esc(run_root)}</code></div>",
        "<div class='controls'><input id='uidSearch' placeholder='Filter visible rows by UID'></div></header><main>",
        "<div class='note'><b>Interpretation note.</b> Related retrieval here is MeSH/Problems oracle-style controlled retrieval. Use it to test whether related examples help the VLM, not as final no-leakage Vision-RAG performance.</div>",
        "<section class='grid'>",
        *(card_html(s) for s in summaries),
        card_html(final_summary),
        "</section>",
        final_pair_table(final_df, args.max_final_pairs),
    ]
    for name in EXPERIMENT_ORDER:
        body.append(sample_table(name, dfs[name], args.max_rows_per_experiment))
    body.extend([f"</main><script>{js()}</script></body></html>"])
    out_html.write_text("\n".join(body), encoding="utf-8")
    print(f"saved: {out_html}", flush=True)


if __name__ == "__main__":
    main()
