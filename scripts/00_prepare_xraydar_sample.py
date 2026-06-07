#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""Download a small X-Raydar multimodal sample for plug-and-play validation."""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
from pathlib import Path
from urllib.parse import quote
from urllib.request import Request, urlopen

DEFAULT_REPO_ID = "dnamodel/xraydar-multimodal"
DEFAULT_REVISION = "main"


def _download_from_hf(repo_id: str, filename: str, raw_dir: Path, revision: str = DEFAULT_REVISION) -> Path:
    """Download one dataset file through the public resolve URL."""
    out_path = raw_dir / filename
    if out_path.exists():
        return out_path
    out_path.parent.mkdir(parents=True, exist_ok=True)
    encoded = quote(filename)
    url = f"https://huggingface.co/datasets/{repo_id}/resolve/{revision}/{encoded}"
    req = Request(url, headers={"User-Agent": "vision-rag-cxr-xraydar-smoke"})
    with urlopen(req, timeout=120) as response, out_path.open("wb") as f:
        shutil.copyfileobj(response, f)
    return out_path


def _link_or_copy(src: Path, dst: Path, force: bool) -> None:
    if dst.exists() or dst.is_symlink():
        if not force:
            return
        dst.unlink()
    try:
        dst.symlink_to(src.resolve())
    except OSError:
        shutil.copy2(src, dst)


def _load_jsonl(path: Path):
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare a small X-Raydar image+report sample.")
    parser.add_argument("--dataset-root", default="data/xraydar_sample")
    parser.add_argument("--repo-id", default=DEFAULT_REPO_ID)
    parser.add_argument("--revision", default=DEFAULT_REVISION)
    parser.add_argument("--max-samples", type=int, default=24)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    dataset_root = Path(args.dataset_root)
    raw_dir = dataset_root / "raw"
    image_dir = dataset_root / "images"
    label_dir = dataset_root / "label"
    raw_dir.mkdir(parents=True, exist_ok=True)
    image_dir.mkdir(parents=True, exist_ok=True)
    label_dir.mkdir(parents=True, exist_ok=True)

    annotations_path = _download_from_hf(args.repo_id, "annotations.jsonl", raw_dir, revision=args.revision)

    rows = []
    for record in _load_jsonl(annotations_path):
        report = str(record.get("report_text", "") or "").strip()
        image_file = str(record.get("image_file", "") or "").strip()
        if not report or not image_file:
            continue
        local_image = _download_from_hf(args.repo_id, image_file, raw_dir, revision=args.revision)
        staged_image = image_dir / Path(image_file).name
        _link_or_copy(local_image, staged_image, force=args.force)
        consensus = record.get("consensus_labels") or []
        report_labels = record.get("report_labels") or []
        label_text = " | ".join(str(x) for x in [*consensus, *report_labels] if str(x).strip())
        rows.append(
            {
                "uid": str(record.get("xray_id", Path(image_file).stem)),
                "frontal_path": staged_image.name,
                "findings": report,
                "impression": report,
                "report_text": report,
                "mesh": "",
                "problems": label_text,
                "image_description": "X-Raydar frontal chest X-ray",
                "xraydar_consensus_labels": "|".join(map(str, consensus)),
                "xraydar_report_labels": "|".join(map(str, report_labels)),
                "source_image_file": image_file,
            }
        )
        if len(rows) >= int(args.max_samples):
            break

    if not rows:
        raise RuntimeError("No X-Raydar rows with image_file and report_text were found.")

    reports_csv = label_dir / "xraydar_reports.csv"
    with reports_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    manifest = {
        "dataset": args.repo_id,
        "dataset_root": str(dataset_root),
        "annotations_path": str(annotations_path),
        "reports_csv": str(reports_csv),
        "image_root": str(image_dir),
        "rows": len(rows),
        "license_note": "Academic research and non-commercial evaluation only; see the X-Raydar dataset card.",
    }
    (dataset_root / "DATASET_READY.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(manifest, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"[prepare_xraydar_sample] ERROR: {exc}", file=sys.stderr)
        sys.exit(1)
