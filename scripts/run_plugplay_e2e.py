#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""Config-driven plug-and-play E2E Vision-RAG pipeline."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from vision_rag_cxr.data.generic_cxr_adapter import prepare_generic_cxr_dataset
from vision_rag_cxr.data.indiana_preprocessor import preprocess_indiana
from vision_rag_cxr.data.splitters import create_splits
from vision_rag_cxr.evaluation.rag_generation_comparison import compare_rag_generation
from vision_rag_cxr.experiments.final_rag_experiment import FinalRAGExperiment
from vision_rag_cxr.rag.build_database import build_support_database
from vision_rag_cxr.utils.io import ensure_dir, load_yaml


DEFAULT_STAGES = ["preprocess", "split", "build_db", "generate", "compare"]


def _load(path: str | None) -> dict:
    return load_yaml(path) if path else {}


def _merge(base: dict, override: dict | None) -> dict:
    out = dict(base)
    if override:
        out.update({k: v for k, v in override.items() if v is not None})
    return out


def _stage_list(text: str | None) -> list[str]:
    if not text:
        return DEFAULT_STAGES
    if text.lower() == "all":
        return DEFAULT_STAGES
    return [s.strip() for s in text.split(",") if s.strip()]


def _first_existing(*paths: Path) -> Path:
    for path in paths:
        if path.exists():
            return path
    return paths[0]


def _run_preprocess(cfg: dict, output_dir: Path) -> Path:
    dataset_cfg = cfg.get("dataset", {})
    adapter = str(dataset_cfg.get("adapter", "indiana")).lower()
    stage_out = Path(dataset_cfg.get("output_dir", output_dir / "preprocessed"))

    if adapter in {"indiana", "iu", "iu_xray"}:
        data_config = _merge(_load(dataset_cfg.get("config", "configs/data/indiana.yaml")), dataset_cfg.get("overrides"))
        data_config["output_dir"] = str(stage_out)
        preprocess_indiana(data_config)
        return stage_out / "indiana_paired_samples.csv"

    if adapter in {"generic_csv", "generic", "canonical_builder"}:
        data_config = _merge(_load(dataset_cfg.get("config")), dataset_cfg.get("overrides"))
        data_config["output_dir"] = str(stage_out)
        prepare_generic_cxr_dataset(data_config)
        return stage_out / "canonical_samples.csv"

    if adapter in {"canonical_csv", "prepared_csv"}:
        path = Path(dataset_cfg["canonical_csv"])
        if not path.exists():
            raise FileNotFoundError(f"canonical_csv not found: {path}")
        return path

    raise ValueError(f"Unsupported dataset adapter: {adapter}")


def _run_split(cfg: dict, data_csv: Path, output_dir: Path) -> Path:
    split_cfg = cfg.get("split", {})
    split_config = _merge(_load(split_cfg.get("config", "configs/split/stratified_70_30.yaml")), split_cfg.get("overrides"))
    stage_out = Path(split_cfg.get("output_dir", output_dir / "splits"))
    split_config["output_dir"] = str(stage_out)
    if split_cfg.get("seeds") is not None:
        split_config["seeds"] = split_cfg["seeds"]
    create_splits(str(data_csv), split_config)
    seed = split_config.get("seeds", [0])[0]
    return stage_out / f"split_seed_{seed}.csv"


def _run_build_db(cfg: dict, split_csv: Path, output_dir: Path) -> Path:
    retrieval_cfg = cfg.get("retrieval", {})
    retrieval_config = _merge(_load(retrieval_cfg.get("config", "configs/retrieval/mesh_problem_oracle.yaml")), retrieval_cfg.get("overrides"))
    stage_out = Path(retrieval_cfg.get("output_dir", output_dir / "rag_db"))
    retrieval_config["output_dir"] = str(stage_out)
    build_support_database(str(split_csv), retrieval_config)
    return stage_out


def _experiment_config(cfg: dict, split_csv: Path, rag_dir: Path, output_dir: Path, max_inference_samples: int | None) -> dict[str, Any]:
    exp_cfg = cfg.get("experiment", {})
    retrieval_cfg = cfg.get("retrieval", {})
    rag_dir = Path(exp_cfg.get("rag_dir", rag_dir))
    metadata_path = _first_existing(rag_dir / "support_metadata.parquet", rag_dir / "support_metadata.csv")

    out = {
        "experiment_name": exp_cfg.get("experiment_name", cfg.get("pipeline_name", "plugplay_e2e")),
        "task_type": "impression",
        "rag_mode": exp_cfg.get("rag_mode", "related"),
        "generator_config": exp_cfg.get("generator_config", "configs/models/medgemma_placeholder.yaml"),
        "retrieval_config": exp_cfg.get("retrieval_config", retrieval_cfg.get("config", "configs/retrieval/mesh_problem_oracle.yaml")),
        "split_csv": str(split_csv),
        "support_metadata_path": str(metadata_path),
        "image_embeddings_path": str(rag_dir / "image_embeddings.npy"),
        "text_embeddings_path": str(rag_dir / "text_embeddings.npy"),
        "label_vectors_path": str(rag_dir / "label_vectors.npy"),
        "faiss_index_path": str(rag_dir / "faiss_index" / "support.index"),
        "top_k": int(exp_cfg.get("top_k", 5)),
        "seed": int(exp_cfg.get("seed", 0)),
        "prompt_version": exp_cfg.get("prompt_version", "plugplay_e2e_v1"),
        "output_dir": str(exp_cfg.get("output_dir", output_dir / "final_rag_vs_no_rag")),
    }
    if exp_cfg.get("style_profile_path"):
        out["style_profile_path"] = exp_cfg["style_profile_path"]
    if max_inference_samples is not None:
        out["max_inference_samples"] = int(max_inference_samples)
    elif exp_cfg.get("max_inference_samples") is not None:
        out["max_inference_samples"] = int(exp_cfg["max_inference_samples"])

    for key, value in exp_cfg.get("overrides", {}).items():
        out[key] = value
    return out


def _run_generate(cfg: dict, split_csv: Path, rag_dir: Path, output_dir: Path, max_inference_samples: int | None) -> Path:
    exp_config = _experiment_config(cfg, split_csv, rag_dir, output_dir, max_inference_samples)
    gen_cfg = load_yaml(exp_config["generator_config"])
    ensure_dir(exp_config["output_dir"])
    (Path(exp_config["output_dir"]) / "experiment_config.resolved.json").write_text(
        json.dumps(exp_config, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    FinalRAGExperiment(exp_config).run(gen_cfg)
    return Path(exp_config["output_dir"]) / "predictions.csv"


def _run_compare(cfg: dict, predictions_csv: Path, output_dir: Path) -> dict[str, Path]:
    compare_cfg = cfg.get("comparison", {})
    out = {
        "predictions_path": str(predictions_csv),
        "output_dir": str(compare_cfg.get("output_dir", output_dir / "comparison")),
        "labeler_backend": compare_cfg.get("labeler_backend", "keyword_fallback"),
        "uncertain_policy": compare_cfg.get("uncertain_policy", "u_one"),
    }
    return compare_rag_generation(out)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a config-driven Vision-RAG CXR E2E pipeline.")
    parser.add_argument("--config", default="configs/pipelines/indiana_smoke.yaml")
    parser.add_argument("--stages", default="all", help="Comma-separated stages or 'all'.")
    parser.add_argument("--max-inference-samples", type=int, default=None)
    args = parser.parse_args()

    cfg = load_yaml(args.config)
    output_dir = ensure_dir(cfg.get("output_dir", "outputs/plugplay_e2e"))
    stages = _stage_list(args.stages)

    state: dict[str, Any] = {"config": args.config, "stages": stages, "output_dir": str(output_dir)}
    dataset_cfg = cfg.get("dataset", {})
    adapter = str(dataset_cfg.get("adapter", "indiana")).lower()
    default_preprocessed_name = "canonical_samples.csv" if adapter in {"generic_csv", "generic", "canonical_builder"} else "indiana_paired_samples.csv"
    data_csv = Path(dataset_cfg.get("prepared_csv", output_dir / "preprocessed" / default_preprocessed_name))
    split_csv = Path(cfg.get("split", {}).get("split_csv", output_dir / "splits" / "split_seed_0.csv"))
    rag_dir = Path(cfg.get("retrieval", {}).get("output_dir", output_dir / "rag_db"))
    predictions_csv = Path(cfg.get("experiment", {}).get("predictions_csv", output_dir / "final_rag_vs_no_rag" / "predictions.csv"))

    if "preprocess" in stages:
        data_csv = _run_preprocess(cfg, Path(output_dir))
    if "split" in stages:
        split_csv = _run_split(cfg, data_csv, Path(output_dir))
    if "build_db" in stages:
        rag_dir = _run_build_db(cfg, split_csv, Path(output_dir))
    if "generate" in stages:
        predictions_csv = _run_generate(cfg, split_csv, rag_dir, Path(output_dir), args.max_inference_samples)
    if "compare" in stages:
        paths = _run_compare(cfg, predictions_csv, Path(output_dir))
        state["comparison"] = {k: str(v) for k, v in paths.items()}

    state.update(
        {
            "data_csv": str(data_csv),
            "split_csv": str(split_csv),
            "rag_dir": str(rag_dir),
            "predictions_csv": str(predictions_csv),
        }
    )
    manifest_path = Path(output_dir) / "pipeline_manifest.json"
    manifest_path.write_text(json.dumps(state, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(state, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
