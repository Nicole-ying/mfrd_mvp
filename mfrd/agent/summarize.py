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
    """Simple rule-based reflection (fallback)"""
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

def make_llm_reflection(llm_client, top_candidates: List, kept_failures: List, env_id: str, iteration: int) -> List[str]:
    """
    Use LLM to generate insightful reflection based on iteration results.
    
    Args:
        llm_client: LLM client (OpenAI, Ollama, etc.)
        top_candidates: List of top performing candidates
        kept_failures: List of failed candidates
        env_id: Environment ID
        iteration: Current iteration number
    
    Returns:
        List of reflection bullets
    """
    if not top_candidates:
        return ["No successful candidates. Next iteration: increase K, simplify reward, clip magnitudes."]
    
    # Prepare data for LLM
    best = top_candidates[0]
    
    # Build analysis context
    analysis_data = {
        "iteration": iteration,
        "env_id": env_id,
        "best_candidate": {
            "name": best.name,
            "description": best.description,
            "code": best.code,
            "fitness_score": best.metrics.gt_eval_mean_return,
            "fitness_std": best.metrics.gt_eval_std_return,
            "shaped_reward": best.metrics.shaped_train_mean_ep_return,
            "component_stats": {k: {"mean": v.mean, "std": v.std, "min": v.min, "max": v.max} 
                               for k, v in best.component_stats.items()},
        },
        "all_candidates_performance": [
            {
                "name": c.name,
                "fitness_score": c.metrics.gt_eval_mean_return,
                "failure": c.failure_tag
            }
            for c in (top_candidates + kept_failures)
        ],
        "failures": [
            {
                "name": f.name,
                "failure_tag": f.failure_tag,
                "failure_detail": f.failure_detail[:200] if f.failure_detail else None
            }
            for f in kept_failures
        ] if kept_failures else []
    }
    
    # Build prompt for LLM
    system_prompt = """You are an expert in reinforcement learning and reward shaping. 
Your task is to analyze the results of a reward function iteration and provide insightful, actionable feedback.

Focus on:
1. Identifying potential bugs or design flaws in the reward function
2. Analyzing component statistics for anomalies
3. Suggesting concrete improvements for the next iteration
4. Detecting common mistakes (e.g., penalties being added instead of subtracted)

Be concise but insightful. Each bullet point should be actionable."""

    user_prompt = f"""Analyze the following iteration results for {env_id}:

**Best Candidate:**
- Name: {analysis_data['best_candidate']['name']}
- Description: {analysis_data['best_candidate']['description']}
- Fitness Score: {analysis_data['best_candidate']['fitness_score']:.2f} (std: {analysis_data['best_candidate']['fitness_std']:.2f})
- Shaped Reward: {analysis_data['best_candidate']['shaped_reward']:.2f}

**Reward Function Code:**
```python
{analysis_data['best_candidate']['code']}
```

**Component Statistics:**
{_format_component_stats(analysis_data['best_candidate']['component_stats'])}

**All Candidates Performance:**
{_format_candidates_performance(analysis_data['all_candidates_performance'])}

**Context:**
- Environment: {env_id} (bipedal walker, goal is to walk forward, max score ~300+)
- Current iteration: {iteration}
- Fitness score is the ground-truth environment reward (higher is better)
- Shaped reward is what the agent trains on (should guide learning)

**Common Issues to Check:**
1. Are penalties being SUBTRACTED (not added) in the total reward?
2. Are any components nearly constant (std ≈ 0)?
3. Is the fitness score reasonable for this environment?
4. Does the shaped reward correlate with fitness?
5. Are there any obvious bugs in the reward function?

Provide 3-5 concise, actionable reflection bullets. Format as a JSON array of strings.
Example: ["Issue: penalty terms are being added instead of subtracted", "Suggestion: remove constant 'alive' component", "Next: try velocity-based rewards"]
"""

    try:
        # Call LLM
        response = llm_client.complete_json(
            system_prompt,
            user_prompt,
            temperature=0.3,  # Lower temperature for more focused analysis
            max_tokens=500
        )
        
        # Extract bullets
        if isinstance(response, dict) and "bullets" in response:
            bullets = response["bullets"]
        elif isinstance(response, dict) and "reflection" in response:
            bullets = response["reflection"]
        elif isinstance(response, list):
            bullets = response
        else:
            # Fallback: try to extract from response
            bullets = _extract_bullets_from_response(response)
        
        # Validate and clean bullets
        if isinstance(bullets, list) and len(bullets) > 0:
            bullets = [str(b).strip() for b in bullets if b][:8]  # Max 8 bullets
            if bullets:
                return bullets
    
    except Exception as e:
        print(f"Warning: LLM reflection failed: {e}")
        # Fall back to rule-based reflection
    
    # Fallback to rule-based reflection
    return make_reflection_bullets(
        best.component_stats,
        best.metrics.gt_eval_mean_return or float("nan"),
        []
    )

def _format_component_stats(stats: Dict) -> str:
    """Format component statistics for LLM prompt"""
    lines = []
    for name, s in sorted(stats.items(), key=lambda kv: -abs(kv[1]['mean'])):
        lines.append(f"  - {name}: mean={s['mean']:.4f}, std={s['std']:.4f}, min={s['min']:.4f}, max={s['max']:.4f}")
    return "\n".join(lines) if lines else "  (no components)"

def _format_candidates_performance(candidates: List[Dict]) -> str:
    """Format candidates performance for LLM prompt"""
    lines = []
    for i, c in enumerate(candidates[:10], 1):  # Top 10
        if c['failure']:
            lines.append(f"  {i}. {c['name']}: FAILED ({c['failure']})")
        else:
            lines.append(f"  {i}. {c['name']}: {c['fitness_score']:.2f}")
    return "\n".join(lines) if lines else "  (no candidates)"

def _extract_bullets_from_response(response: any) -> List[str]:
    """Try to extract bullet points from various response formats"""
    if isinstance(response, str):
        # Try to parse as JSON
        import json
        try:
            parsed = json.loads(response)
            if isinstance(parsed, list):
                return parsed
            if isinstance(parsed, dict):
                for key in ['bullets', 'reflection', 'insights', 'analysis']:
                    if key in parsed and isinstance(parsed[key], list):
                        return parsed[key]
        except:
            pass
        
        # Try to extract lines starting with - or numbers
        lines = response.split('\n')
        bullets = []
        for line in lines:
            line = line.strip()
            if line.startswith('-') or line.startswith('•') or (len(line) > 2 and line[0].isdigit() and line[1] in '.):'):
                bullets.append(line.lstrip('-•0123456789.): ').strip())
        if bullets:
            return bullets
    
    return []
