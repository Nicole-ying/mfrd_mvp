from __future__ import annotations
import os
import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv
from typing import Dict, Any, Tuple, List
from .env_wrappers import ShapedRewardWrapper
from .eval import evaluate_shaped_and_fitness_raw

def _make_train_vec(env_id: str, reward_fn, reset_fn, seed: int, log_dir: str, n_envs: int) -> Tuple[DummyVecEnv, ShapedRewardWrapper]:
    def make_train_env():
        env = gym.make(env_id)
        env.reset(seed=seed)
        shaped = ShapedRewardWrapper(env, reward_fn, reset_fn, track_components=True)
        return Monitor(shaped, filename=os.path.join(log_dir, "monitor.csv"))
    vec = DummyVecEnv([make_train_env for _ in range(n_envs)])
    shaped_env: ShapedRewardWrapper = vec.envs[0].env  # Monitor -> ShapedRewardWrapper
    return vec, shaped_env

def _chunk_steps(total: int, num_chunks: int) -> List[int]:
    if num_chunks <= 0:
        return [total]
    base = total // num_chunks
    rem = total - base * num_chunks
    chunks = [base] * num_chunks
    # put remainder into last chunk
    chunks[-1] += rem
    # avoid zeros
    return [max(1, c) for c in chunks]

def train_short(
    env_id: str,
    reward_fn,
    reset_fn,
    ppo_params: Dict[str, Any],
    total_timesteps: int,
    seed: int,
    log_dir: str,
    n_envs: int,
    device: str,
    tensorboard: bool,
    num_evals: int,
    eval_episodes: int,
) -> Tuple[PPO, ShapedRewardWrapper, List[dict]]:
    os.makedirs(log_dir, exist_ok=True)

    train_vec, shaped_env = _make_train_vec(env_id, reward_fn, reset_fn, seed, log_dir, n_envs)
    tb_root = log_dir if tensorboard else None

    model = PPO(
        policy=ppo_params.get("policy", "MlpPolicy"),
        env=train_vec,
        n_steps=ppo_params.get("n_steps", 2048),
        batch_size=ppo_params.get("batch_size", 64),
        n_epochs=ppo_params.get("n_epochs", 10),
        gamma=ppo_params.get("gamma", 0.99),
        learning_rate=ppo_params.get("learning_rate", 3e-4),
        ent_coef=ppo_params.get("ent_coef", 0.0),
        vf_coef=ppo_params.get("vf_coef", 0.5),
        clip_range=ppo_params.get("clip_range", 0.2),
        seed=seed,
        device=device,
        verbose=0,
        tensorboard_log=tb_root,
    )

    eval_records: List[dict] = []
    chunks = _chunk_steps(total_timesteps, num_evals if num_evals > 0 else 1)
    cum_steps = 0

    for i, steps in enumerate(chunks):
        model.learn(
            total_timesteps=steps,
            tb_log_name="tensorboard_1",
            reset_num_timesteps=(i == 0),
            progress_bar=False,
        )
        cum_steps += int(steps)
        # raw per-episode eval values for this checkpoint
        if eval_episodes > 0:
            ev = evaluate_shaped_and_fitness_raw(env_id, model, reward_fn, reset_fn, eval_episodes, seed=seed + 10000, deterministic=True)
            ev.update({"phase": "short", "eval_idx": i, "timesteps": cum_steps})
            eval_records.append(ev)

    return model, shaped_env, eval_records

def train_long(
    model: PPO,
    env_id: str,
    reward_fn,
    reset_fn,
    seed: int,
    log_dir: str,
    total_timesteps: int,
    num_evals: int,
    eval_episodes: int,
) -> List[dict]:
    """Continue training for long phase, and collect raw eval records."""
    eval_records: List[dict] = []
    chunks = _chunk_steps(total_timesteps, num_evals if num_evals > 0 else 1)
    cum_steps = 0
    for i, steps in enumerate(chunks):
        model.learn(
            total_timesteps=steps,
            tb_log_name="tensorboard_2",
            reset_num_timesteps=False,
            progress_bar=False,
        )
        cum_steps += int(steps)
        if eval_episodes > 0:
            ev = evaluate_shaped_and_fitness_raw(env_id, model, reward_fn, reset_fn, eval_episodes, seed=seed + 20000, deterministic=True)
            ev.update({"phase": "long", "eval_idx": i, "timesteps": cum_steps})
            eval_records.append(ev)
    return eval_records
