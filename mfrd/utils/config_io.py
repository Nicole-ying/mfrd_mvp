from __future__ import annotations
from typing import Any, Dict
import json, os
import yaml

def load_config(path: str) -> Dict[str, Any]:
    ext = os.path.splitext(path)[1].lower()
    with open(path, "r", encoding="utf-8") as f:
        if ext in [".yaml", ".yml"]:
            return yaml.safe_load(f) or {}
        if ext == ".json":
            return json.load(f)
        raise ValueError(f"Unsupported config extension: {ext}")
