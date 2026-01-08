from __future__ import annotations
import os, csv, math
from typing import Dict, List
import numpy as np
from mfrd.memory.schemas import ComponentStats

def read_monitor_returns(monitor_csv: str, last_n: int = 20) -> float:
    if not os.path.exists(monitor_csv):
        return float("nan")
    lines = []
    with open(monitor_csv, "r", encoding="utf-8") as f:
        for line in f:
            if line.startswith("#"):
                continue
            lines.append(line)
    if not lines:
        return float("nan")
    reader = csv.DictReader(lines)
    ep_rews = []
    for r in reader:
        try:
            ep_rews.append(float(r["r"]))
        except Exception:
            pass
    if not ep_rews:
        return float("nan")
    ep_rews = ep_rews[-last_n:]
    return float(np.mean(ep_rews))

def component_stats_from_values(values: Dict[str, List[float]]) -> Dict[str, ComponentStats]:
    out: Dict[str, ComponentStats] = {}
    for k, vs in values.items():
        if not vs:
            continue
        arr = np.asarray(vs, dtype=np.float32)
        out[k] = ComponentStats(mean=float(arr.mean()), std=float(arr.std()), min=float(arr.min()), max=float(arr.max()))
    return out

def make_reflection_bullets(component_stats: Dict[str, ComponentStats], gt_mean: float, notes: List[str]) -> List[str]:
    bullets: List[str] = []
    bullets.append(f"GT eval mean return (fitness): {gt_mean:.2f}.")
    bullets.extend(notes[:3])
    for k, s in sorted(component_stats.items(), key=lambda kv: -abs(kv[1].mean)):
        if math.isfinite(s.std) and s.std < 1e-6:
            bullets.append(f"Component '{k}' nearly constant (std≈0). Consider removing or making it state-dependent.")
        if abs(s.mean) > 50:
            bullets.append(f"Component '{k}' magnitude large (mean={s.mean:.2f}). Consider rescaling/clipping.")
    if not component_stats:
        bullets.append("No component stats recorded; ensure reward() returns (total, components_dict) numeric.")
    return bullets[:12]
