from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from vision_rag_cxr.data.cxrclip_precomputed import prepare_cxrclip_split
from vision_rag_cxr.utils.io import load_yaml


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare paired split CSV from precomputed CXR-CLIP RAG pickles.")
    parser.add_argument("--config", default="configs/experiments/cxrclip_textgrad_rag_vs_no_rag.yaml")
    parser.add_argument("--database-path")
    parser.add_argument("--query-path")
    parser.add_argument("--image-root")
    parser.add_argument("--output-dir")
    parser.add_argument("--output-csv")
    args = parser.parse_args()

    cfg = load_yaml(args.config) if args.config else {}
    if args.database_path:
        cfg["database_path"] = args.database_path
    if args.query_path:
        cfg["query_path"] = args.query_path
    if args.image_root:
        cfg["image_root"] = args.image_root
    if args.output_dir:
        cfg["cxrclip_split_output_dir"] = args.output_dir
    prep_cfg = {
        "database_path": cfg["database_path"],
        "query_path": cfg["query_path"],
        "image_root": cfg.get("image_root", "data/indiana/images/images_normalized"),
        "output_dir": cfg.get("cxrclip_split_output_dir", "outputs/cxrclip_precomputed"),
    }
    if args.output_csv:
        prep_cfg["output_csv"] = args.output_csv

    paths = prepare_cxrclip_split(prep_cfg)
    print(f"split_csv: {paths['split_csv']}")
    print(f"summary: {paths['summary']}")


if __name__ == "__main__":
    main()
