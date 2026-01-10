from __future__ import annotations
from pydantic import BaseModel, Field
from typing import Dict, List, Optional, Literal, Any
import time

class CandidateMetrics(BaseModel):
    shaped_train_mean_ep_return: Optional[float] = None
    gt_eval_mean_return: Optional[float] = None
    gt_eval_std_return: Optional[float] = None
    final_gt_eval_mean_return: Optional[float] = None
    final_gt_eval_std_return: Optional[float] = None

class ComponentStats(BaseModel):
    mean: float
    std: float
    min: float
    max: float

class CandidateCard(BaseModel):
    cand_id: str
    iteration: int
    sample_idx: int
    name: str
    description: str
    code: str
    code_sha256: str
    ppo_params: Dict[str, Any]
    seed: int
    failure_tag: Optional[str] = None
    failure_detail: Optional[str] = None
    train_steps_short: int = 0
    train_steps_long: int = 0
    metrics: CandidateMetrics = Field(default_factory=CandidateMetrics)
    component_stats: Dict[str, ComponentStats] = Field(default_factory=dict)
    train_evals_short: List[Dict[str, Any]] = Field(default_factory=list)
    created_at: float = Field(default_factory=lambda: time.time())

class ReflectionNote(BaseModel):
    iteration: int
    bullets: List[str]
    created_at: float = Field(default_factory=lambda: time.time())

class DecisionTrace(BaseModel):
    iteration: int
    k: int
    rationale: List[str]
    short_steps: int
    long_steps: int
    long_topk: int
    created_at: float = Field(default_factory=lambda: time.time())

class STMState(BaseModel):
    env_id: str
    seed: int
    iteration: int = 0
    task_context: Dict[str, Any] = Field(default_factory=dict)
    top_candidates: List[CandidateCard] = Field(default_factory=list)
    kept_failures: List[CandidateCard] = Field(default_factory=list)
    reflection: Optional[ReflectionNote] = None
    decision: Optional[DecisionTrace] = None

class LTMEntry(BaseModel):
    entry_type: Literal["reward_pattern", "failure_mode", "scheduling_policy"]
    title: str
    content: Dict[str, Any]
    tags: List[str] = Field(default_factory=list)
    created_at: float = Field(default_factory=lambda: time.time())
    evidence: Dict[str, Any] = Field(default_factory=dict)
