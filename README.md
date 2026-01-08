# MFRD (Memory-First Reward Designer) — MVP v3

Adds:
- `--config` (YAML/JSON) + CLI overrides
- Stable-Eureka-like artifacts per iteration/sample:
  - prompt_user.txt / prompt_system.txt / prompt.txt
  - llm_response.txt and llm_response_full.json
  - reward_code.txt
  - evals.json
  - tensorboard_1/ event files (SB3)
  - model.zip (and model_short.zip for short phase)
  - env_code/env.py snapshot (best-effort)

Pipeline: LLM generates reward -> PPO trains on shaped reward -> evaluate on GT env reward (fitness)

## Install
```bash
pip install -r requirements.txt
```

## Run with config
```bash
python -m mfrd.scripts.run_mvp --config configs/bipedalwalker_ollama.yaml
```

Override example:
```bash
python -m mfrd.scripts.run_mvp --config configs/bipedalwalker_ollama.yaml --seed 1 --iterations 5
```
