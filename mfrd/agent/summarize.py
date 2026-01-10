from __future__ import annotations
import os, csv, math, json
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
    return _normalize_bullets(bullets)

def make_llm_reflection(
    llm_client,
    top_candidates: List,
    kept_failures: List,
    env_id: str,
    iteration: int,
    previous_state: Dict | None = None,
    memory_pack: Dict | None = None,
) -> List[str]:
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
        return _normalize_bullets(["No successful candidates. Next iteration: increase K, simplify reward, clip magnitudes."])

    best = top_candidates[0]
    all_candidates = top_candidates + kept_failures
    fitness_scores = [
        c.metrics.gt_eval_mean_return
        for c in top_candidates
        if c.metrics.gt_eval_mean_return is not None
    ]
    fitness_summary = {
        "count_success": len(top_candidates),
        "count_failures": len(kept_failures),
        "best_fitness": max(fitness_scores) if fitness_scores else None,
        "mean_fitness": float(np.mean(fitness_scores)) if fitness_scores else None,
        "median_fitness": float(np.median(fitness_scores)) if fitness_scores else None,
    }
    analysis_data = {
        "iteration": iteration,
        "env_id": env_id,
        "best_candidate": _candidate_summary(best, include_code=True),
        "candidate_summaries": [_candidate_summary(c, include_code=False) for c in all_candidates],
        "failures": [
            {
                "name": f.name,
                "failure_tag": f.failure_tag,
                "failure_detail": f.failure_detail[:300] if f.failure_detail else None,
            }
            for f in kept_failures
        ],
        "fitness_summary": fitness_summary,
        "previous_iteration": _previous_iteration_summary(previous_state),
        "memory_pack": memory_pack or {},
    }
    
    # Build prompt for LLM
    system_prompt = """You are an expert in reinforcement learning and reward shaping.
Your task is to analyze iteration results and produce a compact reflection that can guide the next iteration.

Focus on:
1. Cross-candidate trends (what improved vs regressed)
2. Component statistics anomalies and scaling issues
3. Failure modes and likely root causes
4. Concrete, testable improvements for the next iteration
5. Consistency with previous iteration and retrieved memory

    Return 5-10 concise, actionable bullets."""

    user_prompt = f"""Analyze the iteration results for {env_id}.
Use ALL provided data: current candidates, failures, previous iteration summary, and memory pack.

Best candidate (with code and component stats):
{json.dumps(analysis_data['best_candidate'], ensure_ascii=False, indent=2)}

Candidate summaries:
{json.dumps(analysis_data['candidate_summaries'], ensure_ascii=False, indent=2)}

Failures:
{json.dumps(analysis_data['failures'], ensure_ascii=False, indent=2)}

Fitness summary:
{json.dumps(analysis_data['fitness_summary'], ensure_ascii=False, indent=2)}

Previous iteration summary:
{json.dumps(analysis_data['previous_iteration'], ensure_ascii=False, indent=2)}

Memory pack:
{json.dumps(analysis_data['memory_pack'], ensure_ascii=False, indent=2)}

Return a JSON object with key "bullets" containing a list of 5-10 strings. Each bullet should be a distilled recommendation or diagnosis."""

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
            bullets = [str(b).strip() for b in bullets if b]
            if bullets:
                return _normalize_bullets(bullets)
    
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

def _normalize_bullets(bullets: List[str], min_count: int = 5, max_count: int = 10) -> List[str]:
    cleaned = [b.strip().rstrip(".") + "." for b in bullets if b and str(b).strip()]
    cleaned = cleaned[:max_count]
    fallback = [
        "Verify penalties are subtracted and reward signs align with the task objective.",
        "Check component magnitudes and clip or rescale to keep totals within a stable range.",
        "Remove or redesign nearly constant components to improve learning signal.",
        "Inspect failure tags for systematic bugs (compile errors, NaNs, invalid math).",
        "Prefer fewer, state-dependent terms and validate correlation with fitness.",
    ]
    idx = 0
    while len(cleaned) < min_count and idx < len(fallback):
        if fallback[idx] not in cleaned:
            cleaned.append(fallback[idx])
        idx += 1
    return cleaned[:max_count]

def _candidate_summary(card, include_code: bool = False) -> Dict:
    stats = _top_component_stats(card.component_stats)
    summary = {
        "name": card.name,
        "description": card.description,
        "iteration": card.iteration,
        "sample_idx": card.sample_idx,
        "fitness_score": card.metrics.gt_eval_mean_return,
        "fitness_std": card.metrics.gt_eval_std_return,
        "final_fitness_score": card.metrics.final_gt_eval_mean_return,
        "shaped_reward": card.metrics.shaped_train_mean_ep_return,
        "failure_tag": card.failure_tag,
        "component_stats": stats,
    }
    if include_code:
        summary["code"] = card.code
    return summary

def _top_component_stats(component_stats: Dict[str, ComponentStats], top_n: int = 6) -> Dict[str, Dict[str, float]]:
    sorted_items = sorted(component_stats.items(), key=lambda kv: -abs(kv[1].mean))
    trimmed = {}
    for k, v in sorted_items[:top_n]:
        trimmed[k] = {"mean": v.mean, "std": v.std, "min": v.min, "max": v.max}
    return trimmed

def _previous_iteration_summary(previous_state: Dict | None) -> Dict:
    if not previous_state:
        return {}
    prev_reflection = previous_state.get("reflection") or {}
    prev_candidates = previous_state.get("top_candidates") or []
    summarized = []
    for c in prev_candidates[:3]:
        summarized.append(
            {
                "name": c.get("name"),
                "fitness_score": c.get("metrics", {}).get("gt_eval_mean_return"),
                "final_fitness_score": c.get("metrics", {}).get("final_gt_eval_mean_return"),
                "components": list((c.get("component_stats") or {}).keys())[:6],
            }
        )
    return {
        "iteration": previous_state.get("iteration"),
        "reflection_bullets": prev_reflection.get("bullets") or [],
        "top_candidates": summarized,
        "decision": previous_state.get("decision") or {},
    }
