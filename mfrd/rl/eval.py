from __future__ import annotations
import gymnasium as gym
from stable_baselines3.common.base_class import BaseAlgorithm
from typing import Callable, Dict, List, Tuple, Any, Optional
import numpy as np

def evaluate_shaped_and_fitness_raw(
    env_id: str,
    model: BaseAlgorithm,
    reward_fn: Callable,
    reset_fn: Callable,
    n_eval_episodes: int,
    seed: int = 0,
    deterministic: bool = True,
) -> Dict[str, Any]:
    """Run evaluation episodes collecting:
    - fitness_score: original env reward return per episode (ground-truth)
    - reward: shaped reward return per episode (LLM reward)
    - episode_length: steps per episode
    - components: per-episode sums for each reward component key

    Returns raw per-episode values (lists). This mirrors stable-eureka-style evals.json,
    but keeps components flexible per environment.
    """
    env = gym.make(env_id)
    fitness_scores: List[float] = []
    shaped_returns: List[float] = []
    ep_lengths: List[int] = []
    # list of dicts (per episode)
    ep_comp_sums: List[Dict[str, float]] = []

    for ep in range(n_eval_episodes):
        obs, info = env.reset(seed=seed + ep)
        try:
            reset_fn()
        except Exception:
            pass
        done = False
        ep_fit = 0.0
        ep_shaped = 0.0
        ep_len = 0
        comp_sum: Dict[str, float] = {}

        while not done:
            action, _ = model.predict(obs, deterministic=deterministic)
            next_obs, gt_reward, terminated, truncated, info = env.step(action)
            # shaped reward (and components)
            shaped, comps = reward_fn(obs, action, next_obs, info)
            try:
                ep_fit += float(gt_reward)
            except Exception:
                ep_fit += 0.0
            try:
                ep_shaped += float(shaped)
            except Exception:
                ep_shaped += 0.0
            if isinstance(comps, dict):
                for k, v in comps.items():
                    try:
                        comp_sum[k] = comp_sum.get(k, 0.0) + float(v)
                    except Exception:
                        pass

            obs = next_obs
            ep_len += 1
            done = bool(terminated) or bool(truncated)

        fitness_scores.append(float(ep_fit))
        shaped_returns.append(float(ep_shaped))
        ep_lengths.append(int(ep_len))
        ep_comp_sums.append(comp_sum)

    env.close()

    # also provide means/std for convenience (not required)
    fs = np.asarray(fitness_scores, dtype=np.float32)
    sr = np.asarray(shaped_returns, dtype=np.float32)
    ln = np.asarray(ep_lengths, dtype=np.int32)

    return {
        "fitness_score": fitness_scores,
        "reward": shaped_returns,
        "episode_length": ep_lengths,
        "component_sums": ep_comp_sums,
        "fitness_score_mean": float(fs.mean()) if len(fs) else float("nan"),
        "fitness_score_std": float(fs.std()) if len(fs) else float("nan"),
        "reward_mean": float(sr.mean()) if len(sr) else float("nan"),
        "reward_std": float(sr.std()) if len(sr) else float("nan"),
        "episode_length_mean": float(ln.mean()) if len(ln) else float("nan"),
    }
