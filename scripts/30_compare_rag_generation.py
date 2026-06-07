from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from vision_rag_cxr.evaluation.rag_generation_comparison import compare_rag_generation
from vision_rag_cxr.utils.io import load_yaml


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare final paired No-RAG vs RAG generation predictions.")
    parser.add_argument("--config", default="configs/experiments/cxrclip_textgrad_rag_vs_no_rag.yaml")
    parser.add_argument("--predictions-path")
    parser.add_argument("--output-dir")
    args = parser.parse_args()

    cfg = load_yaml(args.config) if args.config else {}
    compare_cfg = {
        "predictions_path": args.predictions_path or str(Path(cfg["output_dir"]) / "predictions.csv"),
        "output_dir": args.output_dir or str(Path(cfg["output_dir"]) / "comparison"),
        "labeler_backend": cfg.get("comparison_labeler_backend", "keyword_fallback"),
        "uncertain_policy": cfg.get("uncertain_policy", "u_one"),
    }
    paths = compare_rag_generation(compare_cfg)
    print(f"metrics_by_condition: {paths['metrics_by_condition']}")
    print(f"per_sample_scores: {paths['per_sample_scores']}")
    print(f"paired_delta: {paths['paired_delta']}")
    print(f"comparison_summary: {paths['comparison_summary']}")
    print("")
    print(pd.read_csv(paths["metrics_by_condition"]).to_string(index=False))


if __name__ == "__main__":
    main()
