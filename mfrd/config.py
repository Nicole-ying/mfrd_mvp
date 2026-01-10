from __future__ import annotations
from pydantic import BaseModel, Field
from typing import Literal, Optional

class PPOConfig(BaseModel):
    policy: str = "MlpPolicy"
    n_steps: int = 2048
    batch_size: int = 64
    n_epochs: int = 10
    gamma: float = 0.99
    learning_rate: float = 3e-4
    ent_coef: float = 0.0
    vf_coef: float = 0.5
    clip_range: float = 0.2

class LLMConfig(BaseModel):
    backend: Literal["dummy", "openai", "ollama"] = "dummy"
    temperature: float = 0.7
    max_tokens: int = 1200
    openai_model: str = "gpt-4.1-mini"
    ollama_model: str = "qwen2.5:14b"
    openai_api_base: Optional[str] = None
    ollama_host: str = "http://localhost:11434"
    save_prompts: bool = True
    save_llm_response: bool = True
    use_llm_reflection: bool = True  # Use LLM for generating reflections

class SearchConfig(BaseModel):
    k_min: int = 6
    k_max: int = 10

class BudgetConfig(BaseModel):
    iterations: int = 3
    short_train_steps: int = 50_000
    long_train_steps: int = 200_000
    long_train_topk: int = 2

class EvalConfig(BaseModel):
    eval_episodes: int = 5
    num_evals: int = 5
    final_eval_episodes: int = 10

class LoggingConfig(BaseModel):
    log_dir: str = "runs"
    tensorboard: bool = True
    save_evals_json: bool = True
    save_env_snapshot: bool = True

class RunConfig(BaseModel):
    env_id: str = "BipedalWalker-v3"
    seed: int = 0
    n_envs: int = 4
    device: str = "auto"

    ppo: PPOConfig = Field(default_factory=PPOConfig)
    llm: LLMConfig = Field(default_factory=LLMConfig)
    search: SearchConfig = Field(default_factory=SearchConfig)
    budget: BudgetConfig = Field(default_factory=BudgetConfig)
    eval: EvalConfig = Field(default_factory=EvalConfig)
    logging: LoggingConfig = Field(default_factory=LoggingConfig)

    stm_keep_topk: int = 2
    stm_keep_failures: int = 1
    ltm_write_improvement_threshold: float = 10.0
    ltm_max_entries: int = 500
