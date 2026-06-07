#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""Create minimal TextGrad critic inputs and run a plug-in critic rewrite."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify critic_class plug-in loading.")
    parser.add_argument("--critic-config", default="configs/models/plugin_style_critic.yaml")
    parser.add_argument("--out-dir", default="outputs/plugin_critic_smoke")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    predictions_csv = out_dir / "predictions.csv"
    scores_csv = out_dir / "scores.csv"
    metric_summary_json = out_dir / "metric_summary.json"
    style_profile = out_dir / "style_profile.txt"

    pd.DataFrame(
        [
            {
                "uid": "critic-smoke-1",
                "gt_impression": "Small left pleural effusion.",
                "mesh": "",
                "problems": "pleural effusion",
                "baseline_output_json": json.dumps({"impression": "No acute disease."}),
                "candidate_output_json": json.dumps({"impression": "Small left pleural effusion."}),
            }
        ]
    ).to_csv(predictions_csv, index=False)
    pd.DataFrame(
        [
            {
                "uid": "critic-smoke-1",
                "baseline_abnormal_f1": 0.0,
                "candidate_abnormal_f1": 1.0,
                "delta_candidate_minus_baseline": 1.0,
                "baseline_anatomy_proxy": 0.0,
                "candidate_anatomy_proxy": 1.0,
                "gt_positive_labels_json": json.dumps(["Pleural Effusion"]),
                "baseline_positive_labels_json": json.dumps([]),
                "candidate_positive_labels_json": json.dumps(["Pleural Effusion"]),
            }
        ]
    ).to_csv(scores_csv, index=False)
    metric_summary_json.write_text(json.dumps({"smoke": True, "clinical_f1_delta": 1.0}, indent=2), encoding="utf-8")
    style_profile.write_text("Write concise chest X-ray impressions.\n", encoding="utf-8")

    cmd = [
        sys.executable,
        "scripts/17_rewrite_prompt_with_qwen_critic.py",
        "--critic_config",
        args.critic_config,
        "--predictions_csv",
        str(predictions_csv),
        "--scores_csv",
        str(scores_csv),
        "--metric_summary_json",
        str(metric_summary_json),
        "--style_profile_file",
        str(style_profile),
        "--out_dir",
        str(out_dir / "rewrite"),
        "--max_cases",
        "1",
    ]
    subprocess.run(cmd, check=True)
    print(f"optimized_style_profile: {out_dir / 'rewrite' / 'optimized_style_profile.txt'}")


if __name__ == "__main__":
    main()
