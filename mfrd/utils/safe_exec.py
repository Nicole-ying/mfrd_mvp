from __future__ import annotations
import ast
from typing import Any, Dict, Tuple, Callable

ALLOWED_BUILTINS = {"abs": abs, "min": min, "max": max, "sum": sum, "len": len, "float": float, "int": int, "bool": bool, "range": range}
BANNED_NODES = (ast.Import, ast.ImportFrom, ast.Global, ast.Nonlocal, ast.With, ast.AsyncWith, ast.Lambda, ast.ClassDef, ast.Try, ast.Raise, ast.Delete)
BANNED_NAMES = {"__import__", "open", "exec", "eval", "compile", "input", "__builtins__", "__loader__", "__spec__"}

def _check_ast(tree: ast.AST) -> None:
    for node in ast.walk(tree):
        if isinstance(node, BANNED_NODES):
            raise ValueError(f"Banned AST node: {type(node).__name__}")
        if isinstance(node, ast.Name) and node.id in BANNED_NAMES:
            raise ValueError(f"Banned name: {node.id}")
        if isinstance(node, ast.Attribute) and node.attr.startswith("__"):
            raise ValueError("Banned dunder attribute access")

def compile_reward(code: str) -> Tuple[Callable[..., Any], Callable[..., Any]]:
    tree = ast.parse(code)
    _check_ast(tree)
    g: Dict[str, Any] = {"__builtins__": ALLOWED_BUILTINS}
    l: Dict[str, Any] = {}
    exec(compile(tree, "<reward_code>", "exec"), g, l)
    if "reward" not in l:
        raise ValueError("Reward code must define reward(obs, action, next_obs, info)->(float, dict)")
    return l["reward"], l.get("reset", lambda: None)
