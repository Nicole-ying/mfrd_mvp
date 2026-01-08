from __future__ import annotations
import gymnasium as gym
from typing import Callable, Dict

class ShapedRewardWrapper(gym.Wrapper):
    def __init__(self, env: gym.Env, reward_fn: Callable, reset_fn: Callable = lambda: None, track_components: bool = True):
        super().__init__(env)
        self.reward_fn = reward_fn
        self.reset_fn = reset_fn
        self.track_components = track_components
        self._component_values: Dict[str, list] = {}
        self._last_obs = None

    @property
    def component_values(self) -> Dict[str, list]:
        return self._component_values

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self._last_obs = obs
        self.reset_fn()
        self._component_values = {}
        return obs, info

    def step(self, action):
        next_obs, gt_reward, terminated, truncated, info = self.env.step(action)
        total, comps = self.reward_fn(self._last_obs, action, next_obs, info)
        if self.track_components and isinstance(comps, dict):
            for k, v in comps.items():
                try:
                    self._component_values.setdefault(k, []).append(float(v))
                except Exception:
                    pass
        self._last_obs = next_obs
        return next_obs, float(total), terminated, truncated, info
