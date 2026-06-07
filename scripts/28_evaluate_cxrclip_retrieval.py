from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

# Allow `python scripts/*.py` without installing the package.
REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from vision_rag_cxr.evaluation.cxrclip_retrieval import CXRClipRetrievalEvaluator, parse_top_ks
from vision_rag_cxr.utils.io import load_yaml


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate precomputed CXR-CLIP RAG retrieval quality.")
    parser.add_argument("--config", default="configs/experiments/cxrclip_retrieval_eval.yaml")
    parser.add_argument("--database-path")
    parser.add_argument("--query-path")
    parser.add_argument("--output-dir")
    parser.add_argument("--top-ks", help="Comma-separated values, e.g. 1,3,5,10")
    parser.add_argument("--max-queries", type=int)
    parser.add_argument("--include-same-uid", action="store_true")
    args = parser.parse_args()

    cfg = load_yaml(args.config) if args.config else {}
    if args.database_path:
        cfg["database_path"] = args.database_path
    if args.query_path:
        cfg["query_path"] = args.query_path
    if args.output_dir:
        cfg["output_dir"] = args.output_dir
    if args.top_ks:
        cfg["top_ks"] = list(parse_top_ks(args.top_ks))
    if args.max_queries is not None:
        cfg["max_queries"] = args.max_queries
    if args.include_same_uid:
        cfg["exclude_same_uid"] = False

    paths = CXRClipRetrievalEvaluator(cfg).run()
    aggregate = pd.read_csv(paths["aggregate_metrics"])

    print("CXR-CLIP retrieval evaluation complete.")
    print(f"aggregate_metrics: {paths['aggregate_metrics']}")
    print(f"per_query_metrics: {paths['per_query_metrics']}")
    print(f"retrieved_neighbors: {paths['retrieved_neighbors']}")
    print(f"rag_contexts: {paths['rag_contexts']}")
    print("")
    print(aggregate.to_string(index=False))


if __name__ == "__main__":
    main()
