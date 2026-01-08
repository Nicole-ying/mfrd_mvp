from __future__ import annotations
from .schemas import LTMEntry
from typing import List, Dict, Any, Optional, Tuple
import re

def _tokenize(text: str) -> List[str]:
    return re.findall(r"[a-zA-Z0-9_]+", text.lower())

def simple_retrieve(entries: List[LTMEntry], query: str, topk: int = 5, type_filter: Optional[str] = None) -> List[LTMEntry]:
    qtok = set(_tokenize(query))
    scored: List[Tuple[float, LTMEntry]] = []
    for e in entries:
        if type_filter and e.entry_type != type_filter:
            continue
        doc = e.title + " " + " ".join(e.tags) + " " + " ".join(list(e.content.keys()))
        dtok = set(_tokenize(doc))
        if not dtok:
            continue
        overlap = len(qtok & dtok)
        score = overlap / (1e-6 + len(qtok))
        if score > 0:
            scored.append((score, e))
    scored.sort(key=lambda x: x[0], reverse=True)
    return [e for _, e in scored[:topk]]

def build_memory_pack(entries: List[LTMEntry], env_id: str, reflection_bullets: List[str]) -> Dict[str, Any]:
    query = f"{env_id}. " + " ".join(reflection_bullets[:8])
    return {
        "query": query,
        "reward_patterns": [p.model_dump() for p in simple_retrieve(entries, query, topk=2, type_filter="reward_pattern")],
        "failure_modes": [f.model_dump() for f in simple_retrieve(entries, query, topk=2, type_filter="failure_mode")],
        "scheduling_policies": [p.model_dump() for p in simple_retrieve(entries, query, topk=1, type_filter="scheduling_policy")],
    }
