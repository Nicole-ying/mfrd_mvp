from __future__ import annotations
from .schemas import STMState, CandidateCard, ReflectionNote, DecisionTrace
from typing import List, Optional
import os

class ShortTermMemory:
    def __init__(self, path: str):
        self.path = path
        self.state: Optional[STMState] = None

    def init(self, env_id: str, seed: int, task_context: dict):
        self.state = STMState(env_id=env_id, seed=seed, task_context=task_context)

    def update_iteration(self, iteration: int):
        assert self.state is not None
        self.state.iteration = iteration

    def set_decision(self, decision: DecisionTrace):
        assert self.state is not None
        self.state.decision = decision

    def set_reflection(self, reflection: ReflectionNote):
        assert self.state is not None
        self.state.reflection = reflection

    def set_candidates(self, top_candidates: List[CandidateCard], kept_failures: List[CandidateCard]):
        assert self.state is not None
        self.state.top_candidates = top_candidates
        self.state.kept_failures = kept_failures

    def save(self):
        assert self.state is not None
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        with open(self.path, "w", encoding="utf-8") as f:
            f.write(self.state.model_dump_json(indent=2))
