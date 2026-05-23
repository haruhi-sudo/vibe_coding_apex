"""Workday simulator.

Given a persona context and the current world, ask an LLM to simulate one
work-day's worth of mutations: emails sent/received, files written, docs
updated, calendar events added, sheets populated, etc. The mutations are then
applied through the deterministic dispatcher so the world organically grows
day by day.

The output:
- ``mutations``: list of executed tool calls with their results
- ``world``: new world after applying every mutation
- ``day_summary``: short natural-language summary the LLM produces about the
  day (handed forward to the next workday and to the task miner)
- ``diff``: per-app diff between ``world_before`` and ``world``
"""
from __future__ import annotations

import json
from typing import Any, Dict, List, Tuple

from apex.apps import registry
from apex.functions.call_llms import ModelConfig, call_llm
from apex.functions.deterministic_dispatcher import dispatch
from apex.functions.utils import extract_json, world_diff, world_summary
from apex.functions.world_bootstrap import _format_tool_catalog


SYSTEM_PROMPT = """You are simulating a single day in the life of a working professional. You are given the persona context and a compact snapshot of their current digital workspace. Your job is to emit the tool calls that represent one day of *their* work activity (NOT a third party agent). The output must be strictly valid JSON.

Aim for realism over volume:
- People do focused work in bursts (write a section, send 2 emails, schedule one meeting).
- Subsequent activities should *reference* earlier artifacts: file paths, doc ids, email threads.
- Activity should advance the project state (move forward in the phase).
"""


USER_PROMPT_TEMPLATE = """## Persona context
{persona_context}

## Day index
This is day {day_index} of the observation window. Yesterday's summary:
{previous_summary}

## Current workspace snapshot (compact)
{world_summary}

## Available tools
{tool_catalog}

## Your output

Return strictly valid JSON of this shape:

{{
  "day_label": "Day {day_index} — short subtitle",
  "narrative": "2-4 sentence story of what happened today",
  "mutations": [
    {{"tool_name": "<tool>", "args": {{...}}, "rationale": "<one-line why>"}},
    ...
  ]
}}

Rules:
- Emit between {min_mutations} and {max_mutations} mutations.
- Use AT LEAST 3 different applications across the day.
- Reuse existing ids/paths from the workspace snapshot when relevant.
- New ids you cannot know: omit them and let the tool assign them; just refer to them by description in ``rationale``.
- Avoid destructive operations unless absolutely justified.
- Output ONLY the JSON, no markdown fences.
"""


def simulate_workday(
    persona_context: Dict[str, Any],
    world: Dict[str, Any],
    cfg: ModelConfig,
    *,
    day_index: int,
    previous_summary: str = "",
    min_mutations: int = 6,
    max_mutations: int = 14,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]], str, Dict[str, Any]]:
    """Run one simulated workday.

    Returns ``(new_world, executed_mutations, day_summary, diff)``.
    """
    user_prompt = USER_PROMPT_TEMPLATE.format(
        persona_context=json.dumps(persona_context, ensure_ascii=False, indent=2),
        day_index=day_index,
        previous_summary=previous_summary or "(this is the first day after bootstrap)",
        world_summary=json.dumps(world_summary(world), ensure_ascii=False, indent=2),
        tool_catalog=_format_tool_catalog(),
        min_mutations=min_mutations,
        max_mutations=max_mutations,
    )
    raw_reply = call_llm(SYSTEM_PROMPT, user_prompt, cfg)
    parsed = extract_json(raw_reply) or {}
    if not isinstance(parsed, dict):
        parsed = {}

    narrative = parsed.get("narrative") or parsed.get("day_label") or ""
    raw_mutations = parsed.get("mutations") or []

    before = world
    current = world
    executed: List[Dict[str, Any]] = []
    for i, m in enumerate(raw_mutations, 1):
        if not isinstance(m, dict):
            executed.append({"step": i, "ok": False, "reason": "not_a_dict", "raw": m})
            continue
        name = m.get("tool_name") or m.get("name")
        args = m.get("args") if m.get("args") is not None else m.get("arguments") or {}
        if not name:
            executed.append({"step": i, "ok": False, "reason": "missing_tool_name", "raw": m})
            continue
        result, current = dispatch(name, args, current)
        executed.append({
            "step": i,
            "tool_name": name,
            "args": args,
            "rationale": m.get("rationale"),
            "ok": bool(result.get("ok", False)),
            "result": result,
        })

    diff = world_diff(before, current)
    return current, executed, narrative.strip(), diff
