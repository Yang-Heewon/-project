#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""Create shard split CSVs for multi-GPU inference.

Each shard keeps the full support set and receives a disjoint slice of the
inference set. This lets every worker retrieve from the same support DB while
generating predictions for only its own inference rows.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from vision_rag_cxr.utils.io import ensure_dir


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split_csv", required=True)
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--num_shards", type=int, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max_inference_samples", type=int, default=None)
    parser.add_argument("--no_shuffle", action="store_true")
    args = parser.parse_args()

    if args.num_shards < 1:
        raise ValueError("--num_shards must be >= 1")

    split_df = pd.read_csv(args.split_csv)
    support = split_df[split_df["split"] == "support"].reset_index(drop=True)
    inference = split_df[split_df["split"] == "inference"].reset_index(drop=True)

    if args.max_inference_samples is not None:
        inference = inference.head(args.max_inference_samples).reset_index(drop=True)

    if not args.no_shuffle and len(inference):
        inference = inference.sample(frac=1.0, random_state=args.seed).reset_index(drop=True)

    out_dir = ensure_dir(args.out_dir)
    shard_rows = []
    for shard_idx in range(args.num_shards):
        shard_inference = inference.iloc[shard_idx :: args.num_shards].reset_index(drop=True)
        shard_df = pd.concat([support, shard_inference], ignore_index=True)
        shard_csv = out_dir / f"split_shard_{shard_idx}.csv"
        shard_df.to_csv(shard_csv, index=False)
        shard_rows.append(
            {
                "shard_index": shard_idx,
                "split_csv": str(shard_csv),
                "support_count": int(len(support)),
                "inference_count": int(len(shard_inference)),
            }
        )

    summary = {
        "source_split_csv": str(args.split_csv),
        "num_shards": args.num_shards,
        "seed": args.seed,
        "shuffle_inference": not args.no_shuffle,
        "support_count": int(len(support)),
        "inference_count": int(len(inference)),
        "shards": shard_rows,
    }
    (out_dir / "shard_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    pd.DataFrame(shard_rows).to_csv(out_dir / "shard_summary.csv", index=False)
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
