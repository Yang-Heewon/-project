#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""Convert an arbitrary CXR CSV into the canonical plug-and-play schema."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from vision_rag_cxr.data.generic_cxr_adapter import prepare_generic_cxr_dataset
from vision_rag_cxr.utils.io import load_yaml


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare a generic CXR CSV for Vision-RAG-CXR.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--source-csv", default=None)
    parser.add_argument("--image-root", default=None)
    parser.add_argument("--out-dir", default=None)
    args = parser.parse_args()

    cfg = load_yaml(args.config)
    if args.source_csv:
        cfg["source_csv"] = args.source_csv
    if args.image_root:
        cfg["image_root"] = args.image_root
    if args.out_dir:
        cfg["output_dir"] = args.out_dir

    df = prepare_generic_cxr_dataset(cfg)
    report = {
        "rows": int(len(df)),
        "output_csv": str(Path(cfg.get("output_dir", "outputs/generic_cxr/preprocessed")) / "canonical_samples.csv"),
    }
    print(json.dumps(report, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
