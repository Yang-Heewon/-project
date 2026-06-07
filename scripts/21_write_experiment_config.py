#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""Write a per-shard experiment config for the generic experiment runners."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from vision_rag_cxr.utils.io import ensure_dir


def _optional(path: str | None) -> str | None:
    if path is None or str(path).strip() == "":
        return None
    return str(path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment_name", required=True)
    parser.add_argument("--task_type", required=True, choices=["localization", "impression"])
    parser.add_argument("--rag_mode", required=True, choices=["image_only", "unrelated", "related"])
    parser.add_argument("--split_csv", required=True)
    parser.add_argument("--generator_config", required=True)
    parser.add_argument("--retrieval_config", required=True)
    parser.add_argument("--rag_dir", required=True)
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--config_out", required=True)
    parser.add_argument("--top_k", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--prompt_version", default="common_baseline_rag_mesh_problem_oracle_v1")
    parser.add_argument("--style_profile_path", default=None)
    parser.add_argument("--max_inference_samples", type=int, default=None)
    args = parser.parse_args()

    rag_dir = Path(args.rag_dir)
    cfg: dict[str, Any] = {
        "experiment_name": args.experiment_name,
        "task_type": args.task_type,
        "rag_mode": args.rag_mode,
        "generator_config": args.generator_config,
        "retrieval_config": args.retrieval_config,
        "split_csv": args.split_csv,
        "support_metadata_path": str(rag_dir / "support_metadata.parquet"),
        "image_embeddings_path": str(rag_dir / "image_embeddings.npy"),
        "text_embeddings_path": str(rag_dir / "text_embeddings.npy"),
        "label_vectors_path": str(rag_dir / "label_vectors.npy"),
        "faiss_index_path": str(rag_dir / "faiss_index" / "support.index"),
        "top_k": args.top_k,
        "seed": args.seed,
        "prompt_version": args.prompt_version,
        "output_dir": args.out_dir,
    }
    style_profile_path = _optional(args.style_profile_path)
    if style_profile_path:
        cfg["style_profile_path"] = style_profile_path
    if args.max_inference_samples is not None:
        cfg["max_inference_samples"] = args.max_inference_samples

    config_out = Path(args.config_out)
    ensure_dir(config_out.parent)
    ensure_dir(args.out_dir)
    config_out.write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), encoding="utf-8")
    print(f"wrote: {config_out}", flush=True)


if __name__ == "__main__":
    main()
