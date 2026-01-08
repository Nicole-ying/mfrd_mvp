from __future__ import annotations
from typing import Dict, Any
import json

DUMMY_CODE = '''def reward(obs, action, next_obs, info):
    total = 0.0
    comps = {}
    try:
        dx = float(next_obs[0]) - float(obs[0])
        comps["progress"] = dx
        total += dx
    except Exception:
        comps["progress"] = 0.0
    try:
        s = 0.0
        for i in range(len(action)):
            s += float(action[i]) * float(action[i])
        comps["energy"] = -0.001 * s
        total += comps["energy"]
    except Exception:
        comps["energy"] = 0.0
    if total > 10.0: total = 10.0
    if total < -10.0: total = -10.0
    return float(total), comps
'''

class DummyLLM:
    def complete_json(self, system: str, user: str, temperature: float, max_tokens: int) -> Dict[str, Any]:
        payload = json.loads(user)
        k = int(payload["instructions"]["K"])
        cands = []
        for i in range(k):
            cands.append({"name": f"dummy_v{i}", "description": "Progress minus energy penalty (placeholder).", "code": DUMMY_CODE, "notes": {"scaling":"clipped [-10,10]","expected_effect":"forward"}})
        return {"candidates": cands}
