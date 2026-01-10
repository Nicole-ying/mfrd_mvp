from __future__ import annotations
from typing import Dict, Any
import json

SYSTEM_PROMPT = (
    "You are a senior reinforcement learning researcher and reward engineer. "
    "Write executable Python reward code for a Gymnasium environment. "
    "Return STRICT JSON (no markdown)."
)

def build_user_prompt(env_id: str, task_context: Dict[str, Any], stm: Dict[str, Any], memory_pack: Dict[str, Any], k: int) -> str:
    schema_example = {"candidates":[{"name":"string","description":"string","code":"python code defining reward(obs, action, next_obs, info)->(float, dict)","notes":{"scaling":"string","expected_effect":"string"}}]}
    
    instructions = {
        "K": k,
        "requirements": [
            "Return EXACT JSON with key 'candidates' as a list of length K.",
            "Each 'code' must define reward(obs, action, next_obs, info)->(total_reward, components_dict).",
            "No imports. No file/network I/O. Only basic Python + simple builtins.",
            "Keep per-step reward roughly within [-10, 10]. Clip if needed.",
            "Include components_dict with numeric values for diagnostics.",
            "Task: design a reward function for the BipedalWalker environment.",
            "First read env.py for this environment to understand the task objective and reward component naming.",
            "Infer the required parameters and their meaning directly from env.py; do not assume details not present.",
        ],
        "schema_example": schema_example,
    }
    
    payload = {
        "env_id": env_id,
        "task_context": task_context,
        "short_term_memory": stm,
        "retrieved_long_term_memory": memory_pack,
        "instructions": instructions,
    }
    return json.dumps(payload, ensure_ascii=False, indent=2)  # Add indent for readability
