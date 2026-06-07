from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from vision_rag_cxr.data.cxrclip_precomputed import prepare_cxrclip_split
from vision_rag_cxr.evaluation.rag_generation_comparison import compare_rag_generation
from vision_rag_cxr.experiments.final_rag_experiment import FinalRAGExperiment
from vision_rag_cxr.utils.io import ensure_dir, load_yaml


def main() -> None:
    parser = argparse.ArgumentParser(description="Run TextGrad prompt based CXR-CLIP RAG vs No-RAG comparison.")
    parser.add_argument("--config", default="configs/experiments/cxrclip_textgrad_rag_vs_no_rag.yaml")
    parser.add_argument("--max-samples", type=int)
    parser.add_argument("--generator-config")
    parser.add_argument("--output-dir")
    parser.add_argument("--skip-generation", action="store_true")
    args = parser.parse_args()

    cfg = load_yaml(args.config)
    if args.generator_config:
        cfg["generator_config"] = args.generator_config
    if args.output_dir:
        cfg["output_dir"] = args.output_dir
    if args.max_samples is not None:
        cfg["max_inference_samples"] = args.max_samples

    split_paths = prepare_cxrclip_split(
        {
            "database_path": cfg["database_path"],
            "query_path": cfg["query_path"],
            "image_root": cfg.get("image_root", "data/indiana/images/images_normalized"),
            "output_dir": cfg.get("cxrclip_split_output_dir", "outputs/cxrclip_precomputed"),
            "output_csv": cfg.get("split_csv", "outputs/cxrclip_precomputed/split_seed_0.csv"),
        }
    )
    cfg["split_csv"] = str(split_paths["split_csv"])
    ensure_dir(cfg["output_dir"])

    predictions_path = Path(cfg["output_dir"]) / "predictions.csv"
    if not args.skip_generation:
        gen_cfg = load_yaml(cfg["generator_config"])
        FinalRAGExperiment(cfg).run(gen_cfg)
    elif not predictions_path.exists():
        raise FileNotFoundError(f"--skip-generation was set but predictions do not exist: {predictions_path}")

    compare_paths = compare_rag_generation(
        {
            "predictions_path": str(predictions_path),
            "output_dir": str(Path(cfg["output_dir"]) / "comparison"),
            "labeler_backend": cfg.get("comparison_labeler_backend", "keyword_fallback"),
            "uncertain_policy": cfg.get("uncertain_policy", "u_one"),
        }
    )

    manifest = {
        "config": args.config,
        "split_csv": str(split_paths["split_csv"]),
        "split_summary": str(split_paths["summary"]),
        "predictions": str(predictions_path),
        "comparison": {key: str(value) for key, value in compare_paths.items()},
    }
    manifest_path = Path(cfg["output_dir"]) / "run_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(manifest, indent=2, ensure_ascii=False))
    print("")
    print(pd.read_csv(compare_paths["metrics_by_condition"]).to_string(index=False))


if __name__ == "__main__":
    main()
