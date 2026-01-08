from __future__ import annotations
from typing import Optional
import inspect, importlib

def snapshot_env_source(env) -> Optional[str]:
    try:
        cls = env.unwrapped.__class__
        mod = importlib.import_module(cls.__module__)
        return inspect.getsource(mod)
    except Exception:
        return None
