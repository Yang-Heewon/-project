"""Critic factory for TextGrad-style prompt rewriting."""

from __future__ import annotations

from vision_rag_cxr.models.qwen_critic import QwenCritic
from vision_rag_cxr.utils.plugins import instantiate_from_config


def build_critic(config: dict):
    """Build a critic from a config.

    Custom critics can be plugged in with:

    ``critic_class: my_package.critics.MyCritic``
    """
    plugin = instantiate_from_config(config, "critic_class")
    if plugin is not None:
        return plugin

    name = str(config.get("model_name", "")).lower()
    model_path = str(config.get("model_name_or_path", "")).lower()
    if "qwen" in name or "qwen" in model_path:
        return QwenCritic(config)
    raise ValueError(f"Unsupported critic: {name or model_path}")
