# 提示词改进前后对比

## 改进前（旧版本）

### 提供给LLM的信息
```json
{
  "env_id": "BipedalWalker-v3",
  "task_context": {
    "fitness_definition": "Train on shaped reward; evaluate on ground-truth env reward.",
    "env_id": "BipedalWalker-v3",
    "train_algo": "PPO (SB3)"
  },
  "instructions": {
    "K": 8,
    "requirements": [
      "Return EXACT JSON with key 'candidates' as a list of length K.",
      "Each 'code' must define reward(obs, action, next_obs, info)->(total_reward, components_dict).",
      "No imports. No file/network I/O. Only basic Python + simple builtins.",
      "Keep per-step reward roughly within [-10, 10]. Clip if needed.",
      "Include components_dict with numeric values for diagnostics."
    ]
  }
}
```

### 问题
- ❌ LLM不知道 `obs` 有哪些维度
- ❌ LLM不知道每个维度的含义
- ❌ LLM不知道环境的目标
- ❌ LLM不知道原始奖励函数的设计
- ❌ 没有明确提醒惩罚项要减去
- ❌ 提示词大小：~400字符

### 结果
生成的奖励函数质量差，常见问题：
- 惩罚项被加而不是减
- 使用了不相关的观测维度
- 奖励幅度不合理
- 没有考虑环境的物理特性

---

## 改进后（新版本）

### 新增的环境文档
```json
{
  "environment_documentation": {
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
        "obs[14-23]: 10 lidar rangefinder readings (10个激光雷达测距)"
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
```

### 改进点
- ✅ LLM知道所有24个观测维度的含义
- ✅ LLM知道4个动作维度的含义
- ✅ LLM知道环境的目标（向前走，不摔倒）
- ✅ LLM知道原始奖励函数的设计思路
- ✅ 明确提醒：惩罚项必须减去！
- ✅ 提供了8条具体的设计建议
- ✅ 提示词大小：~3900字符（增加了10倍）

### 预期效果
生成的奖励函数应该：
- ✅ 正确使用减法处理惩罚项
- ✅ 使用正确的观测维度（如obs[2]表示水平速度）
- ✅ 奖励幅度合理
- ✅ 考虑环境的物理特性（如接地状态、躯干角度）
- ✅ 设计更符合任务目标

---

## 对比总结

| 指标 | 改进前 | 改进后 | 提升 |
|------|--------|--------|------|
| 提示词大小 | ~400字符 | ~3900字符 | **10倍** |
| 观测空间说明 | ❌ 无 | ✅ 24维详细说明 | **新增** |
| 动作空间说明 | ❌ 无 | ✅ 4维详细说明 | **新增** |
| 原始奖励函数 | ❌ 无 | ✅ 完整公式+洞察 | **新增** |
| 设计建议 | ❌ 无 | ✅ 8条具体建议 | **新增** |
| 惩罚项提醒 | ❌ 无 | ✅ 明确强调 | **新增** |

---

## 如何测试改进效果

运行新实验：
```bash
python -m mfrd.scripts.run_mvp --config configs/bipedalwalker_ollama.yaml
```

查看生成的奖励函数：
```bash
cat runs/[最新运行]/iteration_0/sample_0/reward_code.txt
```

对比指标：
1. 惩罚项是否正确使用减法
2. 是否使用了正确的观测维度
3. fitness_score是否有明显提升（之前~-90，目标300+）
4. 组件统计是否合理（没有常量组件）
