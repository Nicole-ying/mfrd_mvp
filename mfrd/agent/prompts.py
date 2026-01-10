from __future__ import annotations
from typing import Dict, Any
import json

SYSTEM_PROMPT = (
    "You are a senior reinforcement learning researcher and reward engineer. "
    "Write executable Python reward code for a Gymnasium environment. "
    "Return STRICT JSON (no markdown)."
)

# Environment-specific documentation
ENV_DOCS = {
    "BipedalWalker-v3": {
        "description": "A 4-joint bipedal walker robot. Goal: walk forward as far as possible without falling.",
        "observation_space": {
            "size": 24,
            "components": [
                "obs[0]: hull angle (躯干角度, 保持接近0表示直立)",
                "obs[1]: hull angular velocity (躯干角速度)",
                "obs[2]: horizontal velocity (水平速度, 向前为正)",
                "obs[3]: vertical velocity (垂直速度)",
                "obs[4]: hip_1 joint angle (右髋关节角度)",
                "obs[5]: hip_1 joint speed (右髋关节速度)",
                "obs[6]: knee_1 joint angle (右膝关节角度)",
                "obs[7]: knee_1 joint speed (右膝关节速度)",
                "obs[8]: leg_1 ground contact (右腿接地, 1.0=接地, 0.0=离地)",
                "obs[9]: hip_2 joint angle (左髋关节角度)",
                "obs[10]: hip_2 joint speed (左髋关节速度)",
                "obs[11]: knee_2 joint angle (左膝关节角度)",
                "obs[12]: knee_2 joint speed (左膝关节速度)",
                "obs[13]: leg_2 ground contact (左腿接地, 1.0=接地, 0.0=离地)",
                "obs[14-23]: 10 lidar rangefinder readings (10个激光雷达测距, 1.0=无障碍, <1.0=有障碍)"
            ]
        },
        "action_space": {
            "size": 4,
            "components": [
                "action[0]: hip_1 torque (右髋扭矩, 范围[-1, 1])",
                "action[1]: knee_1 torque (右膝扭矩, 范围[-1, 1])",
                "action[2]: hip_2 torque (左髋扭矩, 范围[-1, 1])",
                "action[3]: knee_2 torque (左膝扭矩, 范围[-1, 1])"
            ]
        },
        "original_reward": {
            "description": "Original environment reward function (for reference)",
            "formula": [
                "forward_reward = 130 * (new_x_position - old_x_position) / SCALE",
                "stability_penalty = 5.0 * abs(hull_angle)",
                "action_penalty = sum(0.00035 * MOTORS_TORQUE * abs(action[i]) for i in range(4))",
                "total = forward_reward - stability_penalty - action_penalty",
                "if fall or out_of_bounds: total = -100"
            ],
            "key_insights": [
                "Main reward: moving forward (向前移动是主要奖励)",
                "Penalty: tilting body (躯干倾斜会被惩罚)",
                "Penalty: using motors (使用电机会有小惩罚)",
                "Large penalty: falling down (摔倒有大惩罚-100)",
                "Target score: 300+ points to solve (目标分数300+)"
            ]
        },
        "reward_design_tips": [
            "CRITICAL: Penalties must be SUBTRACTED, not added! (惩罚项必须减去，不能加！)",
            "Use obs[2] (horizontal velocity) to encourage forward movement",
            "Use obs[0] (hull angle) to encourage staying upright",
            "Use obs[8] and obs[13] (ground contact) to encourage stable walking",
            "Consider rewarding alternating leg contact for natural gait",
            "Avoid constant components (std≈0) - they don't help learning",
            "Keep reward magnitude reasonable: roughly [-10, 10] per step",
            "Use max() and min() for clipping instead of if-else when possible"
        ]
    }
}

def build_user_prompt(env_id: str, task_context: Dict[str, Any], stm: Dict[str, Any], memory_pack: Dict[str, Any], k: int) -> str:
    schema_example = {"candidates":[{"name":"string","description":"string","code":"python code defining reward(obs, action, next_obs, info)->(float, dict)","notes":{"scaling":"string","expected_effect":"string"}}]}
    
    # Get environment-specific documentation
    env_doc = ENV_DOCS.get(env_id, {})
    
    instructions = {
        "K": k,
        "requirements": [
            "Return EXACT JSON with key 'candidates' as a list of length K.",
            "Each 'code' must define reward(obs, action, next_obs, info)->(total_reward, components_dict).",
            "No imports. No file/network I/O. Only basic Python + simple builtins.",
            "Keep per-step reward roughly within [-10, 10]. Clip if needed.",
            "Include components_dict with numeric values for diagnostics.",
            "CRITICAL: Penalties must be SUBTRACTED (use minus sign), not added!",
        ],
        "schema_example": schema_example,
    }
    
    payload = {
        "env_id": env_id,
        "environment_documentation": env_doc,  # Add detailed env info
        "task_context": task_context,
        "short_term_memory": stm,
        "retrieved_long_term_memory": memory_pack,
        "instructions": instructions,
    }
    return json.dumps(payload, ensure_ascii=False, indent=2)  # Add indent for readability
