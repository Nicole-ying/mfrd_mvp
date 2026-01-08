from __future__ import annotations
from typing import Dict, Any, List

class Controller:
    def __init__(self, k_min: int, k_max: int):
        self.k_min = k_min
        self.k_max = k_max

    def decide_k(self, iteration: int, stm_dict: Dict[str, Any]) -> (int, List[str]):
        top = stm_dict.get("top_candidates", []) or []
        fails = stm_dict.get("kept_failures", []) or []
        rationale: List[str] = []
        if iteration == 0:
            k = min(self.k_max, max(self.k_min, 8))
            rationale.append("Iter0: moderate K for robustness.")
        else:
            k = self.k_min
            if len(fails) > 0:
                k = min(self.k_max, self.k_min + 4)
                rationale.append("Failures observed -> increase K.")
            if len(top) > 0:
                gt = top[0].get("metrics", {}).get("gt_eval_mean_return")
                if gt is not None and gt > 200:
                    k = self.k_min
                    rationale.append("Strong GT -> exploit with small K.")
        return int(k), rationale
