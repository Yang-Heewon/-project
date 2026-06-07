"""Runtime plugin helpers.

External users can keep custom adapters/models in their own package and point
configs at them with a dotted class path such as ``my_pkg.models.MyGenerator``.
The object is expected to implement the matching base interface.
"""

from __future__ import annotations

import importlib
import sys
from pathlib import Path
from typing import Any


def load_object(dotted_path: str) -> Any:
    """Load an object from ``package.module:Name`` or ``package.module.Name``."""
    path = str(dotted_path or "").strip()
    if not path:
        raise ValueError("Empty plugin class path.")

    cwd = str(Path.cwd())
    if cwd not in sys.path:
        sys.path.insert(0, cwd)

    if ":" in path:
        module_name, object_name = path.split(":", 1)
    else:
        module_name, _, object_name = path.rpartition(".")

    if not module_name or not object_name:
        raise ValueError(
            f"Invalid plugin class path: {dotted_path!r}. "
            "Use 'package.module.ClassName' or 'package.module:ClassName'."
        )

    module = importlib.import_module(module_name)
    return getattr(module, object_name)


def instantiate_from_config(config: dict, class_key: str) -> Any | None:
    """Instantiate a plugin class if ``class_key`` exists in the config."""
    class_path = config.get(class_key)
    if not class_path:
        return None
    cls = load_object(str(class_path))
    return cls(config)
