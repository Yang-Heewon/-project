"""Support / inference multilabel stratified split.

목표:
- support DB와 inference set의 14-label 질병 분포를 최대한 비슷하게 유지한다.
- split leakage를 방지하기 위해 uid 단위로 나눈다.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from vision_rag_cxr.data.labeler_chexbert import CHEXBERT_LABELS
from vision_rag_cxr.utils.io import ensure_dir


def labels_to_matrix(df: pd.DataFrame, col: str = "chexbert_labels_binary") -> np.ndarray:
    """JSON label dict column을 multi-hot matrix로 변환한다."""
    mat = []
    for x in df[col].tolist():
        d = json.loads(x) if isinstance(x, str) else x
        mat.append([int(d.get(label, 0)) for label in CHEXBERT_LABELS])
    return np.asarray(mat, dtype=np.int64)


def multilabel_split(df: pd.DataFrame, support_ratio: float, seed: int) -> pd.DataFrame:
    """iterative stratification을 우선 사용하고, 실패 시 fallback을 사용한다."""
    y = labels_to_matrix(df)

    try:
        from iterstrat.ml_stratifiers import MultilabelStratifiedShuffleSplit

        splitter = MultilabelStratifiedShuffleSplit(
            n_splits=1,
            test_size=1.0 - support_ratio,
            random_state=seed,
        )
        support_idx, inference_idx = next(splitter.split(np.zeros(len(df)), y))
    except Exception:
        # fallback: multilabel 전체를 문자열 key로 만든 뒤 stratify 시도.
        # 희귀 조합이 많아 실패할 수 있으므로 마지막에는 random split로 간다.
        combo = ["".join(map(str, row)) for row in y]
        try:
            support_idx, inference_idx = train_test_split(
                np.arange(len(df)),
                train_size=support_ratio,
                random_state=seed,
                stratify=combo,
            )
        except Exception:
            support_idx, inference_idx = train_test_split(
                np.arange(len(df)),
                train_size=support_ratio,
                random_state=seed,
                shuffle=True,
            )

    out = df.copy()
    out["split"] = "unused"
    out.loc[out.index[support_idx], "split"] = "support"
    out.loc[out.index[inference_idx], "split"] = "inference"
    out["seed"] = seed
    return out


def compute_split_quality(split_df: pd.DataFrame) -> pd.DataFrame:
    """support/inference label prevalence drift를 계산한다."""
    rows = []
    for label in CHEXBERT_LABELS:
        values = []
        counts = []
        for split in ["support", "inference"]:
            sub = split_df[split_df["split"] == split]
            pos = 0
            for x in sub["chexbert_labels_binary"]:
                d = json.loads(x) if isinstance(x, str) else x
                pos += int(d.get(label, 0))
            prevalence = pos / max(len(sub), 1)
            values.append(prevalence)
            counts.append(pos)
        rows.append(
            {
                "label": label,
                "support_prevalence": values[0],
                "inference_prevalence": values[1],
                "abs_drift": abs(values[0] - values[1]),
                "support_positive_count": counts[0],
                "inference_positive_count": counts[1],
            }
        )
    return pd.DataFrame(rows)


def create_splits(data_csv: str, config: dict) -> None:
    """여러 seed에 대해 split CSV와 quality report를 저장한다."""
    df = pd.read_csv(data_csv).drop_duplicates(subset=["uid"]).reset_index(drop=True)
    out_dir = ensure_dir(config.get("output_dir", "outputs/splits"))

    summaries = ["# Split summary", ""]
    for seed in config.get("seeds", [0]):
        split_df = multilabel_split(df, config.get("support_ratio", 0.7), seed)
        quality = compute_split_quality(split_df)

        split_path = out_dir / f"split_seed_{seed}.csv"
        quality_path = out_dir / f"split_quality_seed_{seed}.csv"
        split_df.to_csv(split_path, index=False)
        quality.to_csv(quality_path, index=False)

        summaries.append(f"## seed {seed}")
        summaries.append(f"- support: {(split_df['split'] == 'support').sum()}")
        summaries.append(f"- inference: {(split_df['split'] == 'inference').sum()}")
        summaries.append(f"- max_abs_drift: {quality['abs_drift'].max():.4f}")
        summaries.append(f"- mean_abs_drift: {quality['abs_drift'].mean():.4f}")
        summaries.append("")

    (out_dir / "split_summary.md").write_text("\n".join(summaries), encoding="utf-8")
