#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""Summarize iterative TextGrad-style prompt epochs and choose a best prompt."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import pandas as pd


def _safe_get(d: dict, path: list[str], default=None):
    cur = d
    for key in path:
        if not isinstance(cur, dict) or key not in cur:
            return default
        cur = cur[key]
    return cur


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run_root", required=True)
    parser.add_argument("--out_dir", default=None)
    args = parser.parse_args()

    run_root = Path(args.run_root)
    out_dir = Path(args.out_dir) if args.out_dir else run_root / "epoch_summary"
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for summary_path in sorted(run_root.glob("epoch_*_candidate/merged/sample_metric_summary.json")):
        epoch_name = summary_path.parts[-3]
        try:
            epoch_index = int(epoch_name.split("_")[1])
        except Exception:
            epoch_index = len(rows)
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        gate = summary.get("lesion_preservation_gate", {}) or {}
        cand = summary.get("candidate_14label_metrics", {}) or {}
        base = summary.get("baseline_14label_metrics", {}) or {}
        style_source = None
        pred_path = summary_path.parent / "sample_predictions.csv"
        if pred_path.exists():
            # The style source is duplicated in each shard summary, not merged; infer from sidecar if possible below.
            pass
        style_path = run_root / "styles" / f"epoch_{epoch_index:02d}_style_profile.txt"
        rows.append({
            "epoch": epoch_index,
            "epoch_name": epoch_name,
            "summary_path": str(summary_path),
            "style_path": str(style_path) if style_path.exists() else "",
            "n": summary.get("n"),
            "baseline_mean": gate.get("baseline_mean"),
            "candidate_mean": gate.get("candidate_mean"),
            "delta_candidate_minus_baseline": gate.get("mean_delta_candidate_minus_baseline"),
            "paired_ttest_pvalue_two_sided": gate.get("paired_ttest_pvalue_two_sided"),
            "noninferiority_pvalue": gate.get("noninferiority_pvalue"),
            "lesion_preservation_pass": bool(gate.get("lesion_preservation_pass", False)),
            "gate_reason": gate.get("reason"),
            "candidate_micro_f1": cand.get("micro_f1"),
            "baseline_micro_f1": base.get("micro_f1"),
            "candidate_macro_f1": cand.get("macro_f1"),
            "baseline_macro_f1": base.get("macro_f1"),
            "candidate_labelwise_accuracy": cand.get("labelwise_accuracy"),
            "baseline_labelwise_accuracy": base.get("labelwise_accuracy"),
            "candidate_hamming_loss": cand.get("hamming_loss"),
            "baseline_hamming_loss": base.get("hamming_loss"),
        })

    if not rows:
        raise FileNotFoundError(f"No epoch summaries found under {run_root}")

    df = pd.DataFrame(rows).sort_values("epoch").reset_index(drop=True)
    df.to_csv(out_dir / "textgrad_epoch_summary.csv", index=False)

    # Confirmed best: pass한 epoch만 우선한다. pass가 없으면 exploratory best를 별도로 표시한다.
    passed = df[df["lesion_preservation_pass"] == True].copy()
    if len(passed):
        candidates = passed
        selection_mode = "confirmed_pass_only"
    else:
        candidates = df.copy()
        selection_mode = "exploratory_no_epoch_passed"

    # 평균 lesion score를 가장 우선하고, tie에서는 non-inferiority p가 낮은 후보를 고른다.
    candidates["_candidate_mean_sort"] = candidates["candidate_mean"].fillna(-1e9)
    candidates["_noninferiority_sort"] = candidates["noninferiority_pvalue"].fillna(1e9)
    candidates["_micro_f1_sort"] = candidates["candidate_micro_f1"].fillna(-1e9)
    best = candidates.sort_values(
        ["_candidate_mean_sort", "_micro_f1_sort", "_noninferiority_sort"],
        ascending=[False, False, True],
    ).iloc[0].to_dict()

    style_path = Path(str(best.get("style_path") or ""))
    if style_path.exists():
        shutil.copyfile(style_path, out_dir / "best_style_profile.txt")

    report = {
        "run_root": str(run_root),
        "selection_mode": selection_mode,
        "best_epoch": int(best["epoch"]),
        "best_epoch_name": best["epoch_name"],
        "best_style_path": str(style_path) if style_path.exists() else None,
        "best_metrics": {k: v for k, v in best.items() if not k.startswith("_")},
        "num_epochs_evaluated": int(len(df)),
        "num_epochs_passed": int(len(passed)),
        "note": "Use confirmed_pass_only for paper-grade prompt selection. exploratory_no_epoch_passed means more iterations/samples are needed.",
    }
    (out_dir / "best_epoch_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
