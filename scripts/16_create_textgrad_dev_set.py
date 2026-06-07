#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""Create a fixed TextGrad dev set from the inference split.

TextGrad prompt optimization은 전체 inference set으로 매 epoch를 돌리면 너무 비싸다.
이 스크립트는 inference split 안에서 100개 내외의 dev set을 고정해서,
prompt 후보를 같은 표본에서 반복 비교할 수 있게 만든다.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from vision_rag_cxr.data.labeler_chexbert import CHEXBERT_LABELS

ABNORMAL_LABELS = [label for label in CHEXBERT_LABELS if label != "No Finding"]


def _json_loads(value: Any) -> dict:
    if isinstance(value, dict):
        return value
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return {}
    try:
        return json.loads(str(value))
    except Exception:
        return {}


def _is_abnormal(value: Any) -> bool:
    labels = _json_loads(value)
    return any(int(labels.get(label, 0)) == 1 for label in ABNORMAL_LABELS)


def _label_counts(df: pd.DataFrame) -> dict[str, int]:
    counts = {label: 0 for label in CHEXBERT_LABELS}
    for value in df["chexbert_labels_binary"]:
        labels = _json_loads(value)
        for label in CHEXBERT_LABELS:
            counts[label] += int(labels.get(label, 0))
    return counts


def _select_dev_set(df: pd.DataFrame, sample_size: int, abnormal_fraction: float, seed: int) -> pd.DataFrame:
    df = df.copy().reset_index(drop=True)
    df["_abnormal"] = df["chexbert_labels_binary"].map(_is_abnormal)

    n_abnormal_target = min(int(round(sample_size * abnormal_fraction)), int(df["_abnormal"].sum()))
    n_normal_target = sample_size - n_abnormal_target

    selected: list[int] = []
    used = set()

    # 희귀 abnormal label은 한 번이라도 들어가게 먼저 확보한다.
    full_counts = _label_counts(df[df["_abnormal"]])
    rare_labels = sorted(ABNORMAL_LABELS, key=lambda label: (full_counts.get(label, 0), label))
    for label in rare_labels:
        if len(selected) >= n_abnormal_target:
            break
        if full_counts.get(label, 0) <= 0:
            continue
        mask = df["chexbert_labels_binary"].map(lambda x, lab=label: int(_json_loads(x).get(lab, 0)) == 1)
        candidates = df[mask & df["_abnormal"] & ~df.index.isin(used)]
        if candidates.empty:
            continue
        idx = int(candidates.sample(n=1, random_state=seed + len(selected)).index[0])
        selected.append(idx)
        used.add(idx)

    abnormal_pool = df[df["_abnormal"] & ~df.index.isin(used)]
    need_abnormal = n_abnormal_target - len(selected)
    if need_abnormal > 0 and not abnormal_pool.empty:
        selected.extend(abnormal_pool.sample(n=min(need_abnormal, len(abnormal_pool)), random_state=seed + 101).index.astype(int).tolist())
        used = set(selected)

    normal_pool = df[(~df["_abnormal"]) & ~df.index.isin(used)]
    if n_normal_target > 0 and not normal_pool.empty:
        selected.extend(normal_pool.sample(n=min(n_normal_target, len(normal_pool)), random_state=seed + 202).index.astype(int).tolist())
        used = set(selected)

    if len(selected) < sample_size:
        rest = df[~df.index.isin(used)]
        if not rest.empty:
            selected.extend(rest.sample(n=min(sample_size - len(selected), len(rest)), random_state=seed + 303).index.astype(int).tolist())

    out = df.loc[selected].sample(frac=1.0, random_state=seed + 404).reset_index(drop=True)
    out = out.drop(columns=["_abnormal"], errors="ignore")
    out["split"] = "inference"
    return out.head(sample_size)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split_csv", default="outputs/production/splits/split_seed_0.csv")
    parser.add_argument("--out_csv", required=True)
    parser.add_argument("--sample_size", type=int, default=100)
    parser.add_argument("--abnormal_fraction", type=float, default=0.65)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    df = pd.read_csv(args.split_csv)
    inference = df[df["split"] == "inference"].reset_index(drop=True)
    if inference.empty:
        raise ValueError(f"No inference rows found in {args.split_csv}")
    if args.sample_size > len(inference):
        raise ValueError(f"sample_size={args.sample_size} > inference rows={len(inference)}")

    dev = _select_dev_set(inference, args.sample_size, args.abnormal_fraction, args.seed)
    out_csv = Path(args.out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    dev.to_csv(out_csv, index=False)

    summary = {
        "split_csv": args.split_csv,
        "out_csv": str(out_csv),
        "sample_size": int(len(dev)),
        "requested_sample_size": int(args.sample_size),
        "abnormal_fraction_requested": float(args.abnormal_fraction),
        "abnormal_count": int(dev["chexbert_labels_binary"].map(_is_abnormal).sum()),
        "normal_count": int((~dev["chexbert_labels_binary"].map(_is_abnormal)).sum()),
        "seed": int(args.seed),
        "full_inference_label_counts": _label_counts(inference),
        "dev_label_counts": _label_counts(dev),
    }
    (out_csv.parent / "dev_set_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
