#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""Merge prediction CSVs produced by sharded experiment workers."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from vision_rag_cxr.utils.io import ensure_dir


def _dedupe_keys(df: pd.DataFrame) -> list[str]:
    keys = ["uid"]
    if "condition" in df.columns:
        keys.append("condition")
    if "experiment_name" in df.columns:
        keys.append("experiment_name")
    return [key for key in keys if key in df.columns]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--shards_dir", required=True)
    parser.add_argument("--out_csv", required=True)
    parser.add_argument("--pattern", default="shard_*/predictions.csv")
    args = parser.parse_args()

    shards_dir = Path(args.shards_dir)
    prediction_files = sorted(shards_dir.glob(args.pattern))
    if not prediction_files:
        raise FileNotFoundError(f"No prediction files found: {shards_dir}/{args.pattern}")

    frames = []
    for path in prediction_files:
        df = pd.read_csv(path)
        df["source_shard_file"] = str(path)
        frames.append(df)
    merged = pd.concat(frames, ignore_index=True)

    keys = _dedupe_keys(merged)
    before = len(merged)
    if keys:
        merged = merged.drop_duplicates(subset=keys, keep="first")

    sort_cols = [col for col in ["experiment_name", "condition", "uid"] if col in merged.columns]
    if sort_cols:
        merged = merged.sort_values(sort_cols).reset_index(drop=True)

    out_csv = Path(args.out_csv)
    ensure_dir(out_csv.parent)
    merged.to_csv(out_csv, index=False)

    summary = {
        "prediction_files": [str(path) for path in prediction_files],
        "rows_before_dedupe": int(before),
        "rows_after_dedupe": int(len(merged)),
        "dedupe_keys": keys,
        "out_csv": str(out_csv),
    }
    (out_csv.parent / "merge_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
