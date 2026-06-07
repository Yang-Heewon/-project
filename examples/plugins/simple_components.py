"""Small plug-in components used to verify class-path based swapping.

These are smoke-test components, not clinical models. They deliberately live
outside ``src/vision_rag_cxr`` to prove that user-owned classes can be loaded
without editing the framework package.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from vision_rag_cxr.data.labeler_chexbert import CHEXBERT_LABELS
from vision_rag_cxr.models.base import BaseCritic, BaseGenerator, BaseVisionEncoder


def _hash_vec(text: str, dim: int) -> np.ndarray:
    digest = hashlib.sha256(text.encode("utf-8", errors="ignore")).digest()
    seed = int.from_bytes(digest[:8], "little")
    rng = np.random.default_rng(seed)
    vec = rng.normal(size=dim).astype("float32")
    vec /= np.linalg.norm(vec) + 1e-8
    return vec


def _labels_from_json(value: Any) -> list[str]:
    if isinstance(value, dict):
        parsed = value
    else:
        try:
            parsed = json.loads(str(value or "{}"))
        except Exception:
            parsed = {}
    return [label for label in CHEXBERT_LABELS if int(parsed.get(label, 0)) == 1]


class PluginHashVisionEncoder(BaseVisionEncoder):
    """Tiny image-aware encoder for plug-in smoke tests.

    It reads the image with PIL, builds simple pixel statistics, and pads them
    with deterministic hash features. This proves the RAG DB builder can use a
    user-supplied vision encoder class.
    """

    def __init__(self, config: dict):
        super().__init__(config)
        self.dim = int(config.get("embedding_dim", 64))

    def encode_image(self, frontal_path: str, lateral_path: str | None = None) -> np.ndarray:
        path = Path(frontal_path)
        with Image.open(path) as image:
            gray = image.convert("L").resize((32, 32))
            arr = np.asarray(gray, dtype="float32") / 255.0
        hist, _ = np.histogram(arr, bins=16, range=(0.0, 1.0), density=False)
        stats = np.asarray(
            [
                arr.mean(),
                arr.std(),
                arr.min(),
                arr.max(),
                float(gray.width) / 4096.0,
                float(gray.height) / 4096.0,
            ],
            dtype="float32",
        )
        base = np.concatenate([hist.astype("float32") / max(hist.sum(), 1), stats])
        if len(base) < self.dim:
            base = np.concatenate([base, _hash_vec(str(path), self.dim - len(base))])
        vec = base[: self.dim].astype("float32")
        vec /= np.linalg.norm(vec) + 1e-8
        return vec

    def encode_text(self, text: str) -> np.ndarray:
        return _hash_vec(text or "", self.dim)


class PluginKeywordGenerator(BaseGenerator):
    """JSON impression generator used only for plug-in wiring checks."""

    def generate_impression(self, sample: dict, prompt: str, context_examples: list[dict] | None = None) -> str:
        labels = _labels_from_json(sample.get("chexbert_labels_binary"))
        context_examples = context_examples or []
        retrieved = [str(ex.get("uid", "")) for ex in context_examples[:3]]
        finding_text = ", ".join(labels[:4]) if labels else "No Finding"
        image_size = ""
        try:
            with Image.open(sample["frontal_path"]) as image:
                image_size = f"{image.width}x{image.height}"
        except Exception:
            image_size = "unknown"
        return json.dumps(
            {
                "impression": f"Plugin smoke impression: {finding_text}.",
                "mentioned_findings": labels,
                "uncertainty_phrases": [],
                "no_finding_claim": labels == ["No Finding"] or not labels,
                "plugin_trace": {
                    "generator_class": self.__class__.__name__,
                    "image_size": image_size,
                    "retrieved_uids": retrieved,
                    "prompt_chars": len(prompt),
                },
            },
            ensure_ascii=False,
        )

    def generate_localization(self, sample: dict, prompt: str, context_examples: list[dict] | None = None) -> dict:
        return {
            "lesions": [],
            "global_impression_optional": "Plugin localization smoke output.",
        }


class PluginStyleCritic(BaseCritic):
    """Tiny critic that returns a valid STYLE_PROFILE rewrite."""

    def critique(self, prediction: str, target: str, sample: dict, metrics: dict) -> str:
        uid = sample.get("uid", "unknown")
        return f"uid={uid}: preserve explicit abnormal findings and avoid unsupported normal statements."

    def rewrite_style_profile(self, current_style_profile: str, critiques: list[str], metric_summary: dict) -> str:
        joined = " ".join(critiques)
        has_normal_warning = bool(re.search(r"normal", joined, flags=re.IGNORECASE))
        extra = " Avoid unsupported normal conclusions." if has_normal_warning else ""
        return (
            "<STYLE_PROFILE>\n"
            "Write concise chest X-ray impressions from the image. "
            "Preserve abnormal findings that are visible or explicitly supported by retrieved examples."
            f"{extra}\n"
            "</STYLE_PROFILE>"
        )
