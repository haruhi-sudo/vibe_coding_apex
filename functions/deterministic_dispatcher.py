"""Deterministic dispatcher: routes tool calls to the owning app simulator.

The dispatcher is the *only* component that mutates world state. It:
1. Looks up the tool in :mod:`apex.apps.registry`.
2. Hands the relevant slice of world state to the app's ``execute``.
3. Splices the returned new app-state back into the world.

It additionally exposes :func:`replay` for running a list of ``(tool_name,
args)`` pairs in sequence (used by the workday simulator, the chain validator
and the LLM judge).
"""
from __future__ import annotations

import copy
import json
import re
from typing import Any, Dict, List, Optional, Tuple

from apex.apps import registry


World = Dict[str, Dict[str, Any]]
ToolCall = Dict[str, Any]  # ``{"name": "...", "arguments": {...}}``


# ---------------------------------------------------------------------------
# Single-call dispatch
# ---------------------------------------------------------------------------


def dispatch(
    tool_name: str,
    args: Dict[str, Any],
    world: World,
) -> Tuple[Dict[str, Any], World]:
    """Execute one tool call against ``world``. Returns ``(result, new_world)``.

    - ``world`` is NOT mutated; the dispatcher copies into the new state.
    - On unknown tool, returns ``({"ok": False, "error_code": "unknown_tool"},
      world)``.
    - On simulator exception, returns a structured error rather than raising.
    """
    try:
        app_name, _ = registry.lookup(tool_name)
    except KeyError:
        return {"ok": False, "error_code": "unknown_tool", "error": f"Unknown tool: {tool_name}"}, world

    module = registry.APPS[app_name]
    app_state = world.get(app_name) or module.initial_state()
    try:
        result, new_app_state = module.execute(tool_name, dict(args or {}), app_state)
    except Exception as exc:  # pragma: no cover - defensive
        return (
            {"ok": False, "error_code": "exception", "error": f"{type(exc).__name__}: {exc}"},
            world,
        )

    if new_app_state is app_state:
        new_world = world
    else:
        new_world = dict(world)
        new_world[app_name] = new_app_state
    return result, new_world


# ---------------------------------------------------------------------------
# Chain replay
# ---------------------------------------------------------------------------


def replay(
    world: World,
    chain: List[ToolCall],
    *,
    stop_on_error: bool = False,
) -> Tuple[World, List[Dict[str, Any]]]:
    """Run a sequence of tool calls; return the final world and per-step outputs.

    Each ``chain`` entry is either ``{"name": ..., "arguments": ...}`` (agent
    style) or ``{"tool_name": ..., "args": ...}`` (data-gen style); both are
    accepted.
    """
    current = copy.deepcopy(world)
    outputs: List[Dict[str, Any]] = []
    for i, raw in enumerate(chain, 1):
        name = raw.get("name") or raw.get("tool_name")
        args = raw.get("arguments") if raw.get("arguments") is not None else raw.get("args") or {}
        if not name:
            outputs.append({"step": i, "ok": False, "error": "missing tool name", "raw": raw})
            if stop_on_error:
                break
            continue
        result, current = dispatch(name, args, current)
        outputs.append({"step": i, "tool_name": name, "args": args, "result": result})
        if stop_on_error and not result.get("ok", True):
            break
    return current, outputs


# ---------------------------------------------------------------------------
# Parsing helpers (agent emits <tool_call>{...}</tool_call> tags)
# ---------------------------------------------------------------------------


_TOOL_CALL_RE = re.compile(r"<tool_call>(.+?)</tool_call>", re.DOTALL)


def parse_tool_calls(text: str) -> List[ToolCall]:
    """Extract and JSON-parse all ``<tool_call>...</tool_call>`` blocks."""
    calls: List[ToolCall] = []
    for raw in _TOOL_CALL_RE.findall(text or ""):
        raw = raw.strip()
        try:
            obj = json.loads(raw)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict) and "name" in obj:
            obj.setdefault("arguments", {})
            calls.append(obj)
    return calls


_FINAL_ANSWER_RE = re.compile(r"<answer>(.+?)</answer>", re.DOTALL)
_FINAL_ANSWER_ALT_RE = re.compile(r"<final_answer>(.+?)</final_answer>", re.DOTALL)


def parse_final_answer(text: str) -> Optional[str]:
    """Extract the final answer from either ``<answer>`` or ``<final_answer>``."""
    for regex in (_FINAL_ANSWER_RE, _FINAL_ANSWER_ALT_RE):
        m = regex.search(text or "")
        if m:
            return m.group(1).strip()
    return None
