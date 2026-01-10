from __future__ import annotations
import os, json, hashlib, traceback, time
from typing import Dict, Any, List
from rich.console import Console
import gymnasium as gym

from mfrd.config import RunConfig
from mfrd.llm.dummy_client import DummyLLM
from mfrd.llm.openai_client import OpenAIClient
from mfrd.llm.ollama_client import OllamaClient
from mfrd.agent.prompts import SYSTEM_PROMPT, build_user_prompt
from mfrd.agent.controller import Controller
from mfrd.agent.summarize import read_monitor_returns, component_stats_from_values, make_reflection_bullets, make_llm_reflection
from mfrd.memory.stm import ShortTermMemory
from mfrd.memory.ltm import LongTermMemory
from mfrd.memory.schemas import CandidateCard, ReflectionNote, DecisionTrace, LTMEntry
from mfrd.memory.retrieval import build_memory_pack
from mfrd.utils.safe_exec import compile_reward
from mfrd.utils.env_snapshot import snapshot_env_source
from mfrd.rl.train import train_short, train_long
from mfrd.rl.eval import evaluate_shaped_and_fitness_raw

console = Console()

def sha(code: str) -> str:
    return hashlib.sha256(code.encode("utf-8")).hexdigest()

def flatten_eval_records(records: list[dict]) -> dict:
    """
    Convert a list of raw eval records (each containing per-episode arrays + component_sums)
    into a stable-eureka-style flat dict where each key maps to a list (per eval checkpoint).
    Values are raw per-episode lists (nested lists).
    Required keys: fitness_score, reward, episode_length.
    Optional component keys: inferred from component_sums.
    """
    flat = {
        "phase": [],
        "timesteps": [],
        "fitness_score": [],
        "reward": [],
        "episode_length": [],
    }

    # Discover all component keys across all episodes and checkpoints
    comp_keys = set()
    for r in records:
        for d in (r.get("component_sums") or []):
            if isinstance(d, dict):
                comp_keys.update(d.keys())

    for k in sorted(comp_keys):
        flat[k] = []

    for r in records:
        flat["phase"].append(r.get("phase", ""))
        flat["timesteps"].append(int(r.get("timesteps", 0)))
        flat["fitness_score"].append([float(x) for x in (r.get("fitness_score") or [])])
        flat["reward"].append([float(x) for x in (r.get("reward") or [])])
        flat["episode_length"].append([int(x) for x in (r.get("episode_length") or [])])

        sums = r.get("component_sums") or []
        for k in sorted(comp_keys):
            vals = []
            for epi in sums:
                try:
                    vals.append(float((epi or {}).get(k, 0.0)))
                except Exception:
                    vals.append(0.0)
            flat[k].append(vals)

    return flat


def save_text(path: str, s: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(s)

def save_json(path: str, obj: Any):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)

class MFRDOrchestrator:
    def __init__(self, cfg: RunConfig):
        self.cfg = cfg
        ts = time.strftime("%Y%m%d_%H%M%S")
        self.run_dir = os.path.join(cfg.logging.log_dir, ts)
        os.makedirs(self.run_dir, exist_ok=True)
        save_json(os.path.join(self.run_dir, "run_config.json"), cfg.model_dump())

        self.stm = ShortTermMemory(path=os.path.join(self.run_dir, "stm.json"))
        self.ltm = LongTermMemory(jsonl_path=os.path.join(self.run_dir, "ltm.jsonl"))
        self.controller = Controller(cfg.search.k_min, cfg.search.k_max)

        schema = {
            "type":"object",
            "properties":{
                "candidates":{
                    "type":"array",
                    "items":{
                        "type":"object",
                        "properties":{
                            "name":{"type":"string"},
                            "description":{"type":"string"},
                            "code":{"type":"string"},
                            "notes":{"type":"object"}
                        },
                        "required":["name","description","code"]
                    }
                }
            },
            "required":["candidates"]
        }

        if cfg.llm.backend == "dummy":
            self.llm = DummyLLM()
        elif cfg.llm.backend == "openai":
            self.llm = OpenAIClient(model=cfg.llm.openai_model, api_base=cfg.llm.openai_api_base)
        elif cfg.llm.backend == "ollama":
            self.llm = OllamaClient(model=cfg.llm.ollama_model, host=cfg.llm.ollama_host, schema=schema)
        else:
            raise ValueError(cfg.llm.backend)

    def run(self):
        task_context = {
            "fitness_definition": "Train on shaped reward; evaluate on ground-truth env reward.",
            "env_id": self.cfg.env_id,
            "train_algo": "PPO (SB3)",
        }
        self.stm.init(self.cfg.env_id, self.cfg.seed, task_context)

        prev_best = None

        for it in range(self.cfg.budget.iterations):
            console.rule(f"[bold cyan]Iteration {it}[/bold cyan]")
            previous_state = None
            if self.stm.state is not None and it > 0:
                previous_state = self.stm.state.model_dump()  # type: ignore
            self.stm.update_iteration(it)
            stm_dict = self.stm.state.model_dump()  # type: ignore

            k, rationale = self.controller.decide_k(it, stm_dict)
            decision = DecisionTrace(
                iteration=it, k=k,
                rationale=rationale or ["Default heuristic."],
                short_steps=self.cfg.budget.short_train_steps,
                long_steps=self.cfg.budget.long_train_steps,
                long_topk=self.cfg.budget.long_train_topk,
            )
            self.stm.set_decision(decision)

            reflection_bullets = (stm_dict.get("reflection") or {}).get("bullets") or []
            memory_pack = build_memory_pack(self.ltm.load_all(max_items=self.cfg.ltm_max_entries), self.cfg.env_id, reflection_bullets)

            user_prompt = build_user_prompt(self.cfg.env_id, task_context, stm_dict, memory_pack, k)

            iter_dir = os.path.join(self.run_dir, f"iteration_{it}")
            os.makedirs(iter_dir, exist_ok=True)

            if self.cfg.llm.save_prompts:
                save_text(os.path.join(iter_dir, "prompt_system.txt"), SYSTEM_PROMPT)
                save_text(os.path.join(iter_dir, "prompt_user.txt"), user_prompt)
                save_text(os.path.join(iter_dir, "prompt.txt"), SYSTEM_PROMPT + "\n\n" + user_prompt)

            resp = self.llm.complete_json(SYSTEM_PROMPT, user_prompt, self.cfg.llm.temperature, self.cfg.llm.max_tokens)
            if self.cfg.llm.save_llm_response:
                save_json(os.path.join(iter_dir, "llm_response_full.json"), resp)

            candidates = resp.get("candidates", [])
            if not isinstance(candidates, list) or not candidates:
                raise RuntimeError("LLM returned no candidates")

            cards: List[CandidateCard] = []
            for idx, cand in enumerate(candidates[:k]):
                code = cand.get("code", "")
                name = cand.get("name", f"cand_{idx}")
                desc = cand.get("description", "")
                cand_id = f"it{it}_s{idx}_{sha(code)[:8]}"

                sample_dir = os.path.join(iter_dir, f"sample_{idx}")
                os.makedirs(sample_dir, exist_ok=True)

                save_text(os.path.join(sample_dir, "prompt.txt"), SYSTEM_PROMPT + "\n\n" + user_prompt)
                save_text(os.path.join(sample_dir, "llm_response.txt"), json.dumps(cand, ensure_ascii=False, indent=2))
                save_text(os.path.join(sample_dir, "reward_code.txt"), code)

                if self.cfg.logging.save_env_snapshot:
                    try:
                        env = gym.make(self.cfg.env_id)
                        src = snapshot_env_source(env)
                        if src is not None:
                            save_text(os.path.join(sample_dir, "env_code", "env.py"), src)
                    except Exception:
                        pass

                card = CandidateCard(
                    cand_id=cand_id, iteration=it, sample_idx=idx,
                    name=name, description=desc, code=code, code_sha256=sha(code),
                    ppo_params=self.cfg.ppo.model_dump(), seed=self.cfg.seed
                )

                try:
                    reward_fn, reset_fn = compile_reward(code)
                except Exception as e:
                    card.failure_tag = "compile_error"
                    card.failure_detail = str(e)
                    cards.append(card)
                    continue

                evals = {"env_id": self.cfg.env_id, "iteration": it, "sample_idx": idx, "cand_id": cand_id, "short": {}, "long": {}, "errors": None}

                try:
                    model, shaped_env, train_evals = train_short(
                        env_id=self.cfg.env_id,
                        reward_fn=reward_fn,
                        reset_fn=reset_fn,
                        ppo_params=self.cfg.ppo.model_dump(),
                        total_timesteps=self.cfg.budget.short_train_steps,
                        seed=self.cfg.seed,
                        log_dir=sample_dir,
                        n_envs=self.cfg.n_envs,
                        device=self.cfg.device,
                        tensorboard=self.cfg.logging.tensorboard,
                        num_evals=self.cfg.eval.num_evals,
                        eval_episodes=self.cfg.eval.eval_episodes,
                    )
                    model.save(os.path.join(sample_dir, "model_short.zip"))

                    shaped_mean = read_monitor_returns(os.path.join(sample_dir, "monitor.csv"))
                    comp_stats = component_stats_from_values(shaped_env.component_values)

                    last_eval = train_evals[-1] if train_evals else {}
                    gt_mean = last_eval.get('fitness_score_mean')
                    gt_std = last_eval.get('fitness_score_std')
                    ep_rewards = last_eval.get('fitness_score')
                    ep_lengths = last_eval.get('episode_length')

                    card.train_steps_short = self.cfg.budget.short_train_steps
                    card.metrics.shaped_train_mean_ep_return = None if shaped_mean != shaped_mean else shaped_mean
                    card.metrics.gt_eval_mean_return = gt_mean
                    card.metrics.gt_eval_std_return = gt_std
                    card.component_stats = comp_stats
                    card.train_evals_short = train_evals

                    evals_flat = flatten_eval_records(train_evals)
                    evals_flat["meta"] = {
                        "env_id": self.cfg.env_id,
                        "iteration": it,
                        "sample_idx": idx,
                        "cand_id": card.cand_id,
                        "eval_episodes": self.cfg.eval.eval_episodes,
                        "num_evals": self.cfg.eval.num_evals,
                        "short_train_steps": self.cfg.budget.short_train_steps,
                    }
                    evals_flat["diagnostics"] = {
                        "shaped_train_mean_ep_return": card.metrics.shaped_train_mean_ep_return,
                        "gt_eval_mean": gt_mean,
                        "gt_eval_std": gt_std,
                    }
                    # Save early (short-only); may be overwritten later if long phase runs
                    save_json(os.path.join(sample_dir, "evals.json"), evals_flat)

                    card.__dict__["_model_obj"] = model
                    card.__dict__["_sample_dir"] = sample_dir
                    cards.append(card)
                except Exception as e:
                    card.failure_tag = "train_or_eval_error"
                    card.failure_detail = str(e) + "\n" + traceback.format_exc()
                    evals["errors"] = card.failure_detail
                    cards.append(card)
                    save_json(os.path.join(sample_dir, "evals.json"), evals)
                    continue

            good = [c for c in cards if c.failure_tag is None and c.metrics.gt_eval_mean_return is not None]
            good.sort(key=lambda c: c.metrics.gt_eval_mean_return or -1e9, reverse=True)
            bad = [c for c in cards if c.failure_tag is not None]

            long_topk = min(self.cfg.budget.long_train_topk, len(good))
            if self.cfg.budget.long_train_steps > 0 and long_topk > 0:
                console.print(f"[yellow]Long phase:[/yellow] continuing training for top-{long_topk} candidates.")
                for c in good[:long_topk]:
                    model = c.__dict__.get("_model_obj")
                    sample_dir = c.__dict__.get("_sample_dir")
                    if model is None or sample_dir is None:
                        continue
                    long_evals = train_long(
                        model=model,
                        env_id=self.cfg.env_id,
                        reward_fn=reward_fn,
                        reset_fn=reset_fn,
                        seed=self.cfg.seed,
                        log_dir=sample_dir,
                        total_timesteps=self.cfg.budget.long_train_steps,
                        num_evals=self.cfg.eval.num_evals,
                        eval_episodes=self.cfg.eval.eval_episodes,
                    )
                    c.train_steps_long = self.cfg.budget.long_train_steps

                    final_ev = evaluate_shaped_and_fitness_raw(self.cfg.env_id, model, reward_fn, reset_fn, self.cfg.eval.final_eval_episodes, seed=self.cfg.seed, deterministic=True)
                    f_mean = final_ev.get('fitness_score_mean')
                    f_std = final_ev.get('fitness_score_std')
                    f_rewards = final_ev.get('fitness_score')
                    f_lengths = final_ev.get('episode_length')
                    c.metrics.final_gt_eval_mean_return = f_mean
                    c.metrics.final_gt_eval_std_return = f_std

                    model.save(os.path.join(sample_dir, "model.zip"))

                    # Rebuild stable-eureka-style evals.json with raw per-episode values
                    short_records = getattr(c, "train_evals_short", []) or []
                    # Offset long checkpoint timesteps so they are global (short+long)
                    for r in long_evals:
                        try:
                            r["timesteps"] = int(self.cfg.budget.short_train_steps) + int(r.get("timesteps", 0))
                        except Exception:
                            pass
                    final_ev.update({
                        "phase": "final",
                        "eval_idx": -1,
                        "timesteps": int(self.cfg.budget.short_train_steps) + int(self.cfg.budget.long_train_steps),
                    })
                    full_records = short_records + long_evals + [final_ev]
                    evals_flat = flatten_eval_records(full_records)
                    evals_flat["meta"] = {
                        "env_id": self.cfg.env_id,
                        "iteration": it,
                        "sample_idx": None,
                        "cand_id": c.cand_id,
                        "eval_episodes": self.cfg.eval.eval_episodes,
                        "num_evals": self.cfg.eval.num_evals,
                        "short_train_steps": self.cfg.budget.short_train_steps,
                        "long_train_steps": self.cfg.budget.long_train_steps,
                        "final_eval_episodes": self.cfg.eval.final_eval_episodes,
                    }
                    evals_flat["diagnostics"] = {
                        "final_gt_eval_mean": f_mean,
                        "final_gt_eval_std": f_std,
                    }
                    save_json(os.path.join(sample_dir, "evals.json"), evals_flat)


                good.sort(key=lambda c: (c.metrics.final_gt_eval_mean_return if c.metrics.final_gt_eval_mean_return is not None else (c.metrics.gt_eval_mean_return or -1e9)), reverse=True)

            top_keep = good[: self.cfg.stm_keep_topk]
            fail_keep = bad[: self.cfg.stm_keep_failures]
            self.stm.set_candidates(top_keep, fail_keep)

            # Generate reflection (LLM-based or rule-based)
            if self.cfg.llm.use_llm_reflection:
                console.print("[yellow]Generating LLM-based reflection...[/yellow]")
                try:
                    bullets = make_llm_reflection(
                        self.llm,
                        top_keep,
                        fail_keep,
                        self.cfg.env_id,
                        it,
                        previous_state=previous_state,
                        memory_pack=memory_pack,
                    )
                    console.print("[green]✓ LLM reflection generated[/green]")
                except Exception as e:
                    console.print(f"[red]✗ LLM reflection failed: {e}[/red]")
                    console.print("[yellow]Falling back to rule-based reflection[/yellow]")
                    # Fallback to rule-based reflection
                    if top_keep:
                        best = top_keep[0]
                        gt = best.metrics.final_gt_eval_mean_return if best.metrics.final_gt_eval_mean_return is not None else (best.metrics.gt_eval_mean_return or float("nan"))
                        notes = []
                        if best.metrics.gt_eval_std_return is not None:
                            notes.append(f"Short GT std: {best.metrics.gt_eval_std_return:.2f}")
                        if best.metrics.final_gt_eval_std_return is not None:
                            notes.append(f"Final GT std: {best.metrics.final_gt_eval_std_return:.2f}")
                        bullets = make_reflection_bullets(best.component_stats, gt, notes)
                    else:
                        bullets = ["No successful candidates. Next iteration: increase K, simplify reward, clip magnitudes."]
            else:
                # Use rule-based reflection
                if top_keep:
                    best = top_keep[0]
                    gt = best.metrics.final_gt_eval_mean_return if best.metrics.final_gt_eval_mean_return is not None else (best.metrics.gt_eval_mean_return or float("nan"))
                    notes = []
                    if best.metrics.gt_eval_std_return is not None:
                        notes.append(f"Short GT std: {best.metrics.gt_eval_std_return:.2f}")
                    if best.metrics.final_gt_eval_std_return is not None:
                        notes.append(f"Final GT std: {best.metrics.final_gt_eval_std_return:.2f}")
                    bullets = make_reflection_bullets(best.component_stats, gt, notes)
                else:
                    bullets = ["No successful candidates. Next iteration: increase K, simplify reward, clip magnitudes."]

            self.stm.set_reflection(ReflectionNote(iteration=it, bullets=bullets))
            self.stm.save()

            console.print("[bold cyan]Reflection:[/bold cyan]")
            for bullet in bullets:
                console.print(f"  • {bullet}")

            console.print("\n[bold]Top candidates:[/bold]")
            for c in top_keep:
                score = c.metrics.final_gt_eval_mean_return if c.metrics.final_gt_eval_mean_return is not None else c.metrics.gt_eval_mean_return
                console.print(f"- {c.cand_id} | fitness≈{score:.2f}")

            if top_keep:
                best_score = top_keep[0].metrics.final_gt_eval_mean_return if top_keep[0].metrics.final_gt_eval_mean_return is not None else top_keep[0].metrics.gt_eval_mean_return
                if best_score is not None:
                    best_score = float(best_score)
                    if prev_best is None or (best_score - prev_best) >= self.cfg.ltm_write_improvement_threshold:
                        prev_best = best_score
                        self.ltm.append(LTMEntry(
                            entry_type="reward_pattern",
                            title=f"{self.cfg.env_id}: pattern from {top_keep[0].cand_id}",
                            tags=[self.cfg.env_id, "ppo", "locomotion"],
                            content={
                                "description": top_keep[0].description,
                                "components": list(top_keep[0].component_stats.keys()),
                                "stability_hint": "keep per-step magnitude small; prefer smooth dense terms; clip totals",
                            },
                            evidence={"fitness": best_score, "iteration": it, "cand_id": top_keep[0].cand_id},
                        ))

        console.rule("[bold green]Done[/bold green]")
        console.print(f"Run saved at: {self.run_dir}")
