from __future__ import annotations
from .schemas import LTMEntry
from typing import List, Optional
import os

class LongTermMemory:
    def __init__(self, jsonl_path: str):
        self.jsonl_path = jsonl_path
        os.makedirs(os.path.dirname(jsonl_path), exist_ok=True)
        if not os.path.exists(jsonl_path):
            open(jsonl_path, "w", encoding="utf-8").close()

    def append(self, entry: LTMEntry):
        with open(self.jsonl_path, "a", encoding="utf-8") as f:
            f.write(entry.model_dump_json() + "\n")

    def load_all(self, max_items: Optional[int] = None) -> List[LTMEntry]:
        items: List[LTMEntry] = []
        with open(self.jsonl_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                items.append(LTMEntry.model_validate_json(line))
                if max_items and len(items) >= max_items:
                    break
        return items
