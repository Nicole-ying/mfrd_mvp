from __future__ import annotations
import argparse
from typing import Any, Dict
from mfrd.config import RunConfig
from mfrd.agent.orchestrator import MFRDOrchestrator
from mfrd.utils.config_io import load_config

def _pop(d: Dict[str, Any], *keys, default=None):
    cur = d
    for k in keys[:-1]:
        if not isinstance(cur, dict):
            return default
        cur = cur.get(k, {})
    if not isinstance(cur, dict):
        return default
    return cur.get(keys[-1], default)

def build_cfg_from_dict(d: Dict[str, Any]) -> RunConfig:
    cfg = RunConfig()
    cfg.env_id = _pop(d, "run", "env_id", default=_pop(d, "env_id", default=cfg.env_id))
    cfg.seed = int(_pop(d, "run", "seed", default=_pop(d, "seed", default=cfg.seed)))
    cfg.n_envs = int(_pop(d, "run", "n_envs", default=_pop(d, "n_envs", default=cfg.n_envs)))
    cfg.device = str(_pop(d, "run", "device", default=_pop(d, "device", default=cfg.device)))
    cfg.budget.iterations = int(_pop(d, "run", "iterations", default=_pop(d, "iterations", default=cfg.budget.iterations)))

    for section_name, section_obj in [("llm", cfg.llm), ("search", cfg.search), ("budget", cfg.budget), ("eval", cfg.eval), ("logging", cfg.logging), ("ppo", cfg.ppo)]:
        sec = d.get(section_name, {})
        if isinstance(sec, dict):
            for k, v in sec.items():
                if hasattr(section_obj, k):
                    setattr(section_obj, k, v)

    for k in ["stm_keep_topk", "stm_keep_failures", "ltm_write_improvement_threshold", "ltm_max_entries"]:
        if k in d:
            setattr(cfg, k, d[k])
    return cfg

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=str, default=None, help="Path to YAML/JSON config.")
    # Common overrides
    p.add_argument("--env", dest="env_id", default=None)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--iterations", type=int, default=None)
    p.add_argument("--device", default=None)
    p.add_argument("--n-envs", type=int, default=None)

    # LLM overrides
    p.add_argument("--llm", choices=["dummy","openai","ollama"], default=None)
    p.add_argument("--openai-model", default=None)
    p.add_argument("--ollama-model", default=None)
    p.add_argument("--ollama-host", default=None)
    p.add_argument("--temperature", type=float, default=None)
    p.add_argument("--max-tokens", type=int, default=None)

    # Search/budget/eval overrides
    p.add_argument("--k-min", type=int, default=None)
    p.add_argument("--k-max", type=int, default=None)
    p.add_argument("--short-steps", type=int, default=None)
    p.add_argument("--long-steps", type=int, default=None)
    p.add_argument("--long-topk", type=int, default=None)
    p.add_argument("--eval-episodes", type=int, default=None)
    p.add_argument("--num-evals", type=int, default=None)
    p.add_argument("--final-eval-episodes", type=int, default=None)

    # Logging overrides
    p.add_argument("--log-dir", default=None)
    p.add_argument("--no-tensorboard", action="store_true")
    p.add_argument("--no-save-prompts", action="store_true")
    p.add_argument("--no-save-llm-response", action="store_true")

    args = p.parse_args()

    cfg_dict: Dict[str, Any] = {}
    if args.config:
        cfg_dict = load_config(args.config) or {}
    cfg = build_cfg_from_dict(cfg_dict)

    # Apply CLI overrides
    if args.env_id: cfg.env_id = args.env_id
    if args.seed is not None: cfg.seed = args.seed
    if args.iterations is not None: cfg.budget.iterations = args.iterations
    if args.device: cfg.device = args.device
    if args.n_envs is not None: cfg.n_envs = args.n_envs

    if args.llm: cfg.llm.backend = args.llm
    if args.openai_model: cfg.llm.openai_model = args.openai_model
    if args.ollama_model: cfg.llm.ollama_model = args.ollama_model
    if args.ollama_host: cfg.llm.ollama_host = args.ollama_host
    if args.temperature is not None: cfg.llm.temperature = args.temperature
    if args.max_tokens is not None: cfg.llm.max_tokens = args.max_tokens

    if args.k_min is not None: cfg.search.k_min = args.k_min
    if args.k_max is not None: cfg.search.k_max = args.k_max
    if args.short_steps is not None: cfg.budget.short_train_steps = args.short_steps
    if args.long_steps is not None: cfg.budget.long_train_steps = args.long_steps
    if args.long_topk is not None: cfg.budget.long_train_topk = args.long_topk
    if args.eval_episodes is not None: cfg.eval.eval_episodes = args.eval_episodes
    if args.num_evals is not None: cfg.eval.num_evals = args.num_evals
    if args.final_eval_episodes is not None: cfg.eval.final_eval_episodes = args.final_eval_episodes

    if args.log_dir: cfg.logging.log_dir = args.log_dir
    if args.no_tensorboard: cfg.logging.tensorboard = False
    if args.no_save_prompts: cfg.llm.save_prompts = False
    if args.no_save_llm_response: cfg.llm.save_llm_response = False

    MFRDOrchestrator(cfg).run()

if __name__ == "__main__":
    main()
