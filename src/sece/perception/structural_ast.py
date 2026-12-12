"""Safe structural AST extraction; parsing only, never eval/exec."""
from __future__ import annotations
import ast
from dataclasses import dataclass
from typing import Tuple

@dataclass(frozen=True)
class ASTGraph:
    node_types: Tuple[str, ...]
    edges: Tuple[Tuple[int, int, str], ...]
    labels: Tuple[str, ...]

def parse_python_ast(source: str, *, max_nodes: int = 10000, max_depth: int = 256) -> ASTGraph:
    if not isinstance(source, str):
        raise TypeError("source must be text")
    if max_nodes <= 0 or max_depth <= 0:
        raise ValueError("limits must be positive")
    root = ast.parse(source, mode="exec")
    nodes, edges, labels = [], [], []
    stack = [(root, -1, "root", 0)]
    while stack:
        node, parent, field_name, depth = stack.pop()
        if depth > max_depth:
            raise ValueError("AST depth limit exceeded")
        index = len(nodes)
        nodes.append(type(node).__name__)
        if len(nodes) > max_nodes:
            raise ValueError("AST node limit exceeded")
        if parent >= 0:
            edges.append((parent, index, field_name))
        label = ""
        if isinstance(node, ast.Name):
            label = node.id
        elif isinstance(node, ast.Constant):
            label = repr(node.value)[:256]
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            label = node.name
        labels.append(label)
        children = list(ast.iter_fields(node))
        for name, value in reversed(children):
            if isinstance(value, ast.AST):
                stack.append((value, index, name, depth + 1))
            elif isinstance(value, list):
                for child in reversed(value):
                    if isinstance(child, ast.AST):
                        stack.append((child, index, name, depth + 1))
    return ASTGraph(tuple(nodes), tuple(edges), tuple(labels))
