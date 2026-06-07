"""Indiana CXR preprocessing pipeline.

역할:
1. 원본 CSV를 읽는다.
2. uid 단위로 frontal + lateral pair만 남긴다.
3. primary_label_source/secondary_label_source 정책에 따라 CheXbert/CheXpert 14-label을 만든다.
4. MeSH + Problems는 auxiliary audit label로 저장한다.
5. 이후 split/RAG/실험에서 사용할 canonical CSV/JSONL을 생성한다.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from vision_rag_cxr.data.label_mapper_mesh_problem import map_mesh_problems_to_labels
from vision_rag_cxr.data.labeler_chexbert import CHEXBERT_LABELS, CheXbertLikeLabeler, select_label_text
from vision_rag_cxr.data.projection_pair_matcher import match_frontal_lateral_pairs
from vision_rag_cxr.utils.io import ensure_dir, save_jsonl


def _json_dumps(value) -> str:
    """CSV에 list/dict를 안전하게 저장하기 위한 작은 helper."""
    return json.dumps(value, ensure_ascii=False)


def preprocess_indiana(config: dict) -> pd.DataFrame:
    """Indiana dataset을 canonical paired sample table로 변환한다."""
    report_csv = config["report_csv"]
    image_root = config["image_root"]
    projection_metadata_path = config.get("projection_metadata_path")
    if projection_metadata_path and not Path(projection_metadata_path).exists():
        projection_metadata_path = None

    raw = pd.read_csv(report_csv)
    paired, warnings = match_frontal_lateral_pairs(
        raw,
        image_root=image_root,
        require_pair=config.get("require_frontal_lateral_pair", True),
        projection_metadata_path=projection_metadata_path,
    )

    labeler = CheXbertLikeLabeler(
        backend=config.get("labeler_backend", "keyword_fallback"),
        checkpoint_path=config.get("chexbert_checkpoint_path"),
        uncertain_policy=config.get("uncertain_policy", "u_one"),
    )

    label_texts = [
        select_label_text(
            row,
            config.get("primary_label_source", "impression"),
            config.get("secondary_label_source", "findings_plus_impression"),
        )
        for _, row in paired.iterrows()
    ]

    chexbert_binary = labeler.label_texts(label_texts)

    rows = []
    for pos, (_, row) in enumerate(paired.iterrows()):
        aux_labels = map_mesh_problems_to_labels(row.get("mesh", ""), row.get("problems", ""))
        record = row.to_dict()
        record["all_image_paths"] = _json_dumps(record.get("all_image_paths", []))
        record["label_text_used"] = label_texts[pos]
        record["primary_label_source"] = config.get("primary_label_source", "impression")
        record["secondary_label_source"] = config.get("secondary_label_source", "findings_plus_impression")
        record["auxiliary_audit_source"] = config.get("auxiliary_audit_source", "mesh_plus_problems")
        record["label_space"] = "CheXpert/CheXbert 14 labels"
        record["uncertain_policy"] = config.get("uncertain_policy", "u_one")
        record["chexbert_labels_binary"] = _json_dumps(chexbert_binary[pos])
        # 실제 CheXbert adapter를 연결하면 raw uncertain label(-1)을 여기에 보존한다.
        record["chexbert_labels_raw"] = _json_dumps(chexbert_binary[pos])
        record["mesh_problem_labels"] = _json_dumps(aux_labels)
        record["anatomy_pathology_phrase"] = " | ".join(
            x for x in [
                str(record.get("mesh", "") or ""),
                str(record.get("problems", "") or ""),
                str(record.get("impression", "") or "")[:300],
                str(record.get("findings", "") or "")[:300],
            ]
            if x.strip()
        )
        rows.append(record)

    out = pd.DataFrame(rows)

    # label별 분포 계산
    label_rows = []
    for label in CHEXBERT_LABELS:
        positives = sum(json.loads(x).get(label, 0) for x in out.get("chexbert_labels_binary", []))
        label_rows.append({"label": label, "positive_count": positives, "prevalence": positives / max(len(out), 1)})
    dist = pd.DataFrame(label_rows)

    out_dir = ensure_dir(config.get("output_dir", "outputs/preprocessed"))
    out.to_csv(out_dir / "indiana_paired_samples.csv", index=False)
    save_jsonl(out.to_dict(orient="records"), out_dir / "indiana_paired_samples.jsonl")
    dist.to_csv(out_dir / "label_distribution.csv", index=False)

    # 전처리 경고/요약 리포트
    report = [
        "# Indiana preprocessing report",
        "",
        f"- total_raw_rows: {len(raw)}",
        f"- paired_uid_count: {len(out)}",
        f"- labeler_backend: {config.get('labeler_backend')}",
        f"- uncertain_policy: {config.get('uncertain_policy')}",
        f"- projection_metadata_path: {projection_metadata_path}",
        "",
        "## Policy",
        f"- primary_label_source: {config.get('primary_label_source', 'impression')}",
        f"- secondary_label_source: {config.get('secondary_label_source', 'findings_plus_impression')}",
        "- MeSH/Problems: auxiliary audit only",
        "- main label type: multi-label, not top-1",
        "",
        "## Warnings",
        "```json",
        json.dumps(warnings, indent=2, ensure_ascii=False)[:20000],
        "```",
    ]
    (out_dir / "preprocess_report.md").write_text("\n".join(report), encoding="utf-8")
    return out
