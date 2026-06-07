"""Indiana CXR frontal/lateral pair 매칭 모듈.

Indiana dataset은 이미지 파일명/CSV row 구조가 환경마다 조금 다를 수 있다.
따라서 이 모듈은 다음 순서로 projection을 추론한다.

1. Kaggle/Open-I의 ``indiana_projections.csv`` 같은 projection metadata가 있으면 그 정보를 우선 사용한다.
2. image column 또는 filename에 frontal/lateral/pa/ap/lat 같은 문자열이 있으면 사용한다.
3. ``indiana_reports.csv``의 image column이 설명문인 환경에서는 uid prefix로 실제 png 파일을 찾는다.
4. 한 uid에 이미지가 2장 이상 있고 명시 정보가 없으면 정렬 후 첫 장을 frontal, 둘째를 lateral로 임시 지정한다.
   이 fallback은 반드시 preprocess_report.md에 warning으로 남겨야 한다.

중요:
- split leakage를 막기 위해 pair matching의 단위는 항상 uid다.
- frontal/lateral이 모두 없으면 해당 uid를 제외한다.
"""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd


FRONTAL_HINTS = ["frontal", "front", "pa", "ap", "posteroanterior", "anteroposterior"]
LATERAL_HINTS = ["lateral", "lat"]


def _safe_text(value) -> str:
    """NaN/None을 빈 문자열로 정규화한다."""
    if pd.isna(value):
        return ""
    return str(value)


def _filename_sort_key(path: str | Path) -> tuple[int, ...]:
    """Indiana filename의 숫자 token 기준 deterministic sort key."""
    nums = re.findall(r"\d+", Path(str(path)).name)
    return tuple(int(n) for n in nums) if nums else (10**9,)


def _looks_like_file_reference(value: str) -> bool:
    """설명문(image description)을 파일명으로 착각해 expensive search를 하지 않게 거른다."""
    s = value.strip()
    if not s:
        return False
    if "/" in s or "\\" in s:
        return True
    if Path(s).suffix:
        return True
    return bool(re.match(r"^\d+[_-]", s))


def infer_projection_from_name(name: str) -> str | None:
    """파일명/문자열에서 projection을 추론한다."""
    s = str(name).lower()
    tokens = re.split(r"[^a-z0-9]+", s)

    # lateral은 lat 한 단어가 매우 강한 힌트다.
    if any(h in tokens or h in s for h in LATERAL_HINTS):
        return "lateral"
    if any(h in tokens or h in s for h in FRONTAL_HINTS):
        return "frontal"
    return None


def find_existing_image_path(image_root: str | Path, image_name: str) -> str | None:
    """CSV/projection metadata에 있는 이름을 실제 파일 경로로 변환한다."""
    root = Path(image_root)
    image_name = _safe_text(image_name).strip()
    if not image_name:
        return None

    candidate = Path(image_name)

    # CSV에 절대 경로가 있으면 그대로 검사한다.
    if candidate.is_absolute() and candidate.exists():
        return str(candidate)

    # CSV에 상대 파일명이 있으면 image_root 아래에서 찾는다.
    direct = root / image_name
    if direct.exists():
        return str(direct)

    # 설명문이면 여기서 멈춘다. rglob를 매 row마다 돌리면 전처리가 매우 느려진다.
    if not _looks_like_file_reference(image_name):
        return None

    # 확장자가 빠져 있거나 하위 폴더가 있을 수 있어 glob로 한 번 더 찾는다.
    stem = candidate.stem if candidate.suffix else image_name
    matches = list(root.rglob(f"{stem}.*"))
    if matches:
        return str(sorted(matches, key=_filename_sort_key)[0])

    return None


def build_uid_prefix_image_index(image_root: str | Path) -> dict[str, list[str]]:
    """image_root를 한 번만 훑어서 uid -> image paths index를 만든다."""
    root = Path(image_root)
    index: dict[str, list[Path]] = {}
    for path in root.iterdir():
        if not path.is_file():
            continue
        if path.suffix.lower() not in {".png", ".jpg", ".jpeg"}:
            continue
        uid = path.name.split("_", 1)[0]
        if uid:
            index.setdefault(uid, []).append(path.resolve())
    return {uid: [str(p) for p in sorted(paths, key=_filename_sort_key)] for uid, paths in index.items()}


def find_uid_prefix_images(image_root: str | Path, uid: str, index: dict[str, list[str]] | None = None) -> list[str]:
    """image column이 파일명이 아닐 때 uid prefix로 실제 IU image 파일들을 찾는다."""
    uid = str(uid).strip()
    if index is not None:
        return index.get(uid, [])
    return build_uid_prefix_image_index(image_root).get(uid, [])


def load_projection_metadata(path: str | Path | None, image_root: str | Path) -> dict[str, list[dict]]:
    """Kaggle/Open-I projection metadata를 uid별 image list로 읽는다.

    기대 column은 보통 ``uid, filename, projection``이다. mirror마다 파일명 column이
    ``image``/``path``/``file``로 조금 달라질 수 있어 후보 이름을 넓게 받는다.
    """
    if not path:
        return {}
    meta_path = Path(path)
    if not meta_path.exists():
        raise FileNotFoundError(f"Projection metadata not found: {meta_path}")

    meta = pd.read_csv(meta_path)
    if "uid" not in meta.columns:
        raise ValueError("projection metadata must contain a uid column")

    filename_col = next((c for c in ["filename", "image", "path", "file", "image_path"] if c in meta.columns), None)
    projection_col = next((c for c in ["projection", "view", "ViewPosition"] if c in meta.columns), None)
    if filename_col is None or projection_col is None:
        raise ValueError("projection metadata must contain filename/image and projection/view columns")

    by_uid: dict[str, list[dict]] = {}
    for _, row in meta.iterrows():
        uid = str(row["uid"]).strip()
        filename = _safe_text(row[filename_col])
        img_path = find_existing_image_path(image_root, filename)
        projection = infer_projection_from_name(_safe_text(row[projection_col]))
        by_uid.setdefault(uid, []).append(
            {
                "path": img_path,
                "projection": projection,
                "image": filename,
                "projection_source": "metadata",
            }
        )
    return by_uid


def match_frontal_lateral_pairs(
    df: pd.DataFrame,
    image_root: str | Path,
    require_pair: bool = True,
    projection_metadata_path: str | Path | None = None,
) -> tuple[pd.DataFrame, dict]:
    """uid별 frontal/lateral pair를 만든다."""
    records = []
    projection_by_uid = load_projection_metadata(projection_metadata_path, image_root)
    uid_image_index = build_uid_prefix_image_index(image_root)
    warnings = {
        "no_image_path": [],
        "missing_projection": [],
        "fallback_projection_used": [],
        "dropped_no_pair": [],
        "projection_metadata_used": bool(projection_by_uid),
    }

    for uid, g in df.groupby("uid"):
        uid_str = str(uid).strip()
        images = [x for x in projection_by_uid.get(uid_str, []) if x.get("path")]

        if not images:
            # indiana_reports.csv의 image column은 "Xray Chest PA and Lateral" 같은 설명문인 경우가 많다.
            # 먼저 명시 파일명으로 해석해보고, 실패하면 uid prefix로 실제 png들을 찾는다.
            for _, row in g.iterrows():
                img_name = row.get("image", "")
                img_path = find_existing_image_path(image_root, img_name)
                if img_path is None:
                    continue
                projection = infer_projection_from_name(img_name) or infer_projection_from_name(img_path)
                images.append({"path": img_path, "projection": projection, "image": img_name, "projection_source": "csv_image"})

        if not images:
            for img_path in find_uid_prefix_images(image_root, uid_str, uid_image_index):
                projection = infer_projection_from_name(img_path)
                images.append({"path": img_path, "projection": projection, "image": Path(img_path).name, "projection_source": "uid_prefix"})

        if not images:
            warnings["no_image_path"].append({"uid": uid_str, "image": _safe_text(g.iloc[0].get("image", ""))})
            if require_pair:
                warnings["dropped_no_pair"].append({"uid": uid_str, "num_images_found": 0})
                continue

        frontal = [x for x in images if x["projection"] == "frontal"]
        lateral = [x for x in images if x["projection"] == "lateral"]
        if images and (not frontal or not lateral):
            warnings["missing_projection"].append({"uid": uid_str, "paths": [x["path"] for x in images]})

        # projection 문자열이 명확하지 않은 경우: 두 장 이상이면 deterministic fallback.
        if (not frontal or not lateral) and len(images) >= 2:
            sorted_images = sorted(images, key=lambda x: _filename_sort_key(x["path"]))
            if not frontal:
                frontal = [sorted_images[0]]
            if not lateral:
                lateral = [sorted_images[1]]
            warnings["fallback_projection_used"].append({"uid": uid_str, "paths": [x["path"] for x in sorted_images[:2]]})

        if require_pair and (not frontal or not lateral):
            warnings["dropped_no_pair"].append({"uid": uid_str, "num_images_found": len(images)})
            continue

        # report text는 uid 단위로 첫 non-empty 값을 사용한다.
        def first_nonempty(col: str) -> str:
            if col not in g.columns:
                return ""
            vals = [_safe_text(v) for v in g[col].fillna("").tolist() if _safe_text(v).strip()]
            return vals[0] if vals else ""

        mesh = first_nonempty("MeSH") or first_nonempty("mesh")
        problems = first_nonempty("Problems") or first_nonempty("problems")
        sorted_images = sorted(images, key=lambda x: _filename_sort_key(x["path"]))

        records.append(
            {
                "uid": uid_str,
                "frontal_path": frontal[0]["path"] if frontal else "",
                "lateral_path": lateral[0]["path"] if lateral else "",
                "num_images_for_uid": len(images),
                "all_image_paths": [x["path"] for x in sorted_images],
                "image_description": first_nonempty("image"),
                "indication": first_nonempty("indication"),
                "comparison": first_nonempty("comparison"),
                "findings": first_nonempty("findings"),
                "impression": first_nonempty("impression"),
                "mesh": mesh,
                "problems": problems,
                "MeSH": mesh,
                "Problems": problems,
            }
        )

    return pd.DataFrame(records), warnings
