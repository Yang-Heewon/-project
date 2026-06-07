#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""Download or unpack the Indiana University CXR dataset into repo-local paths."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import pandas as pd


IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg"}
DEFAULT_KAGGLE_DATASET = "raddar/chest-xrays-indiana-university"


def _run(cmd: list[str]) -> None:
    print("+ " + " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def _unpack_zip(zip_path: Path, raw_dir: Path, force: bool) -> None:
    if not zip_path.exists():
        raise FileNotFoundError(f"zip file not found: {zip_path}")
    marker = raw_dir / ".zip_unpacked"
    if marker.exists() and not force:
        return
    raw_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(raw_dir)
    marker.write_text(str(zip_path.resolve()) + "\n", encoding="utf-8")


def _download_kaggle(dataset: str, raw_dir: Path, force: bool) -> None:
    marker = raw_dir / ".kaggle_downloaded"
    if marker.exists() and not force:
        return
    if shutil.which("kaggle") is None:
        raise RuntimeError(
            "Kaggle CLI is not installed. Install requirements.txt or run "
            "`python -m pip install kaggle`, then place kaggle.json under ~/.kaggle/. "
            "Alternatively pass --zip-path to use a manually downloaded archive."
        )
    raw_dir.mkdir(parents=True, exist_ok=True)
    _run(["kaggle", "datasets", "download", "-d", dataset, "-p", str(raw_dir), "--unzip"])
    marker.write_text(dataset + "\n", encoding="utf-8")


def _csv_has_columns(path: Path, required_any: set[str]) -> bool:
    try:
        df = pd.read_csv(path, nrows=5)
    except Exception:
        return False
    cols = {str(c) for c in df.columns}
    return bool(required_any & cols)


def _choose_report_csv(raw_dir: Path) -> Path:
    preferred = sorted(raw_dir.rglob("indiana_reports.csv"))
    for path in preferred:
        if _csv_has_columns(path, {"uid"}):
            return path

    candidates = []
    for path in raw_dir.rglob("*.csv"):
        try:
            df = pd.read_csv(path, nrows=5)
        except Exception:
            continue
        cols = {str(c) for c in df.columns}
        if "uid" in cols and ({"findings", "impression", "MeSH", "Problems"} & cols):
            candidates.append(path)
    if not candidates:
        raise FileNotFoundError(
            f"Could not find Indiana report CSV under {raw_dir}. "
            "Expected indiana_reports.csv or a CSV with uid plus report columns."
        )
    return sorted(candidates, key=lambda p: (p.name != "indiana_reports.csv", len(str(p))))[0]


def _choose_projection_csv(raw_dir: Path) -> Path | None:
    preferred = sorted(raw_dir.rglob("indiana_projections.csv"))
    if preferred:
        return preferred[0]
    for path in raw_dir.rglob("*.csv"):
        try:
            df = pd.read_csv(path, nrows=5)
        except Exception:
            continue
        cols = {str(c) for c in df.columns}
        if "uid" in cols and ({"projection", "view", "ViewPosition"} & cols):
            return path
    return None


def _iter_images(raw_dir: Path, target_dir: Path) -> list[Path]:
    images = []
    target_resolved = target_dir.resolve()
    for path in raw_dir.rglob("*"):
        if not path.is_file() or path.suffix.lower() not in IMAGE_SUFFIXES:
            continue
        try:
            path.resolve().relative_to(target_resolved)
            continue
        except ValueError:
            pass
        images.append(path)
    return sorted(images)


def _link_or_copy(src: Path, dst: Path, *, copy: bool, force: bool) -> None:
    if dst.exists() or dst.is_symlink():
        if not force:
            return
        dst.unlink()
    if copy:
        shutil.copy2(src, dst)
        return
    try:
        dst.symlink_to(src.resolve())
    except OSError:
        shutil.copy2(src, dst)


def _stage_files(dataset_root: Path, raw_dir: Path, *, copy_images: bool, force: bool) -> dict:
    label_dir = dataset_root / "label"
    image_dir = dataset_root / "images" / "images_normalized"
    label_dir.mkdir(parents=True, exist_ok=True)
    image_dir.mkdir(parents=True, exist_ok=True)

    report_src = _choose_report_csv(raw_dir)
    report_dst = label_dir / "indiana_reports.csv"
    if force or not report_dst.exists():
        shutil.copy2(report_src, report_dst)

    projection_src = _choose_projection_csv(raw_dir)
    projection_dst = None
    if projection_src:
        projection_dst = label_dir / "indiana_projections.csv"
        if force or not projection_dst.exists():
            shutil.copy2(projection_src, projection_dst)

    images = _iter_images(raw_dir, image_dir)
    if not images:
        raise FileNotFoundError(f"No PNG/JPG images found under {raw_dir}.")

    used_names: set[str] = set()
    staged = 0
    for src in images:
        name = src.name
        if name in used_names:
            name = f"{src.parent.name}_{src.name}"
        used_names.add(name)
        dst = image_dir / name
        before = dst.exists() or dst.is_symlink()
        _link_or_copy(src, dst, copy=copy_images, force=force)
        if force or not before:
            staged += 1

    manifest = {
        "dataset_root": str(dataset_root),
        "raw_dir": str(raw_dir),
        "report_csv": str(report_dst),
        "projection_metadata_path": str(projection_dst) if projection_dst else None,
        "image_root": str(image_dir),
        "image_count": len(list(image_dir.iterdir())),
        "newly_staged_images": staged,
        "image_mode": "copy" if copy_images else "symlink_or_copy_fallback",
    }
    (dataset_root / "DATASET_READY.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare Indiana CXR under data/indiana.")
    parser.add_argument("--dataset-root", default="data/indiana")
    parser.add_argument("--kaggle-dataset", default=DEFAULT_KAGGLE_DATASET)
    parser.add_argument("--zip-path", default=None, help="Use a manually downloaded Kaggle/Open-i zip instead of Kaggle CLI.")
    parser.add_argument("--skip-download", action="store_true", help="Only stage files already present under raw/.")
    parser.add_argument("--copy-images", action="store_true", help="Copy images instead of symlinking them.")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    dataset_root = Path(args.dataset_root)
    raw_dir = dataset_root / "raw"
    dataset_root.mkdir(parents=True, exist_ok=True)

    if args.zip_path:
        _unpack_zip(Path(args.zip_path), raw_dir, force=args.force)
    elif not args.skip_download:
        _download_kaggle(args.kaggle_dataset, raw_dir, force=args.force)

    manifest = _stage_files(dataset_root, raw_dir, copy_images=args.copy_images, force=args.force)
    print(json.dumps(manifest, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"[prepare_indiana_dataset] ERROR: {exc}", file=sys.stderr)
        sys.exit(1)
