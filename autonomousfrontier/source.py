# Copyright 2026 DLYog Lab Research Services LLC
# SPDX-License-Identifier: Apache-2.0
"""Read a training script the way the database stores it: settings and code blocks.

A *setting* is a top-level assignment of a literal to an UPPER_CASE name, e.g.
``LR = 3e-4``. A *code block* is a top-level function, class, or method, plus one
``<module>`` block for the remaining top-level code. Settings go into the ``params``
table; changes to blocks go into ``code_changes``. Changing a setting therefore never
shows up as a code change, and vice versa.
"""
from __future__ import annotations

import ast
import copy
import difflib
import hashlib

_LITERAL_ERRORS = (ValueError, TypeError, SyntaxError, MemoryError, RecursionError)


def sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def _setting_nodes(tree: ast.Module):
    """Yield (name, value_node) for each top-level UPPER_CASE = literal assignment."""
    for node in tree.body:
        if isinstance(node, ast.Assign):
            targets = node.targets
        elif isinstance(node, ast.AnnAssign) and node.value is not None:
            targets = [node.target]
        else:
            continue
        try:
            ast.literal_eval(node.value)
        except _LITERAL_ERRORS:
            continue
        for t in targets:
            if isinstance(t, ast.Name) and t.id.isupper():
                yield t.id, node.value


def settings(src: str) -> dict:
    return {name: ast.literal_eval(value) for name, value in _setting_nodes(ast.parse(src))}


def _parse_value(text: str):
    try:
        return ast.literal_eval(text)
    except _LITERAL_ERRORS:
        return text


def apply_settings(src: str, changes: dict[str, str]) -> str:
    """Return src with the named settings replaced. Unknown names raise KeyError."""
    tree = ast.parse(src)
    spans = {name: node for name, node in _setting_nodes(tree)}
    unknown = sorted(set(changes) - set(spans))
    if unknown:
        raise KeyError(f"not a setting in this script: {', '.join(unknown)}")
    lines = src.splitlines(keepends=True)
    # Edit from the bottom up so earlier offsets stay valid.
    for name in sorted(changes, key=lambda n: (spans[n].lineno, spans[n].col_offset), reverse=True):
        node = spans[name]
        new = repr(_parse_value(changes[name]))
        first, last = node.lineno - 1, node.end_lineno - 1
        head = lines[first][: _char_offset(lines[first], node.col_offset)]
        tail = lines[last][_char_offset(lines[last], node.end_col_offset):]
        lines[first: last + 1] = [head + new + tail]
    return "".join(lines)


def _char_offset(line: str, byte_offset: int) -> int:
    # ast reports UTF-8 byte offsets.
    return len(line.encode()[:byte_offset].decode(errors="ignore"))


def blocks(src: str) -> dict[str, tuple[str, str]]:
    """Map block name -> (normalized AST dump, source text)."""
    tree = ast.parse(src)
    setting_ids = {id(v) for _, v in _setting_nodes(tree)}
    out: dict[str, tuple[str, str]] = {}
    rest = []

    def add(name, node):
        out[name] = (ast.dump(node), ast.get_source_segment(src, node) or "")

    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            add(node.name, node)
        elif isinstance(node, ast.ClassDef):
            methods = [n for n in node.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]
            for m in methods:
                add(f"{node.name}.{m.name}", m)
            shell = copy.copy(node)  # the class without its methods
            shell.body = [n for n in node.body if n not in methods] or [ast.Pass()]
            out[node.name] = (ast.dump(shell), ast.get_source_segment(src, node) or "")
        elif getattr(node, "value", None) is not None and id(node.value) in setting_ids:
            continue
        else:
            rest.append(node)
    if rest:
        out["<module>"] = (ast.dump(ast.Module(body=rest, type_ignores=[])),
                           "\n".join(ast.get_source_segment(src, n) or "" for n in rest))
    return out


def code_changes(old: str, new: str) -> list[tuple[str, str, str]]:
    """Blocks that differ between two versions: (block, kind, unified diff)."""
    a, b = blocks(old), blocks(new)
    changes = []
    for name in sorted(set(a) | set(b)):
        if name in a and name in b and a[name][0] == b[name][0]:
            continue
        kind = "added" if name not in a else "removed" if name not in b else "changed"
        before = a[name][1].splitlines() if name in a else []
        after = b[name][1].splitlines() if name in b else []
        diff = "\n".join(difflib.unified_diff(before, after, "before", "after", lineterm="", n=2))
        changes.append((name, kind, diff))
    return changes
