"""World bootstrap.

Given a single ``persona`` string (e.g. an entry from
``configs/persona_5K.jsonl``), call an LLM to:
1. Invent a concrete *project context* the persona is working in (project
   name, current phase, stakeholders, key concepts).
2. Emit an initial batch of *seed mutations* — a handful of files, emails,
   calendar events, docs and sheets — that represent the state the persona's
   workspace is in on "day 0".

These seed mutations are routed through the deterministic dispatcher, so they
are guaranteed to obey the app schemas (and any failures are reported but do
not crash the pipeline).

The returned tuple is ``(persona_context, world)`` where ``persona_context``
is a dict the workday simulator and task miner re-read on every later round.
"""
from __future__ import annotations

import json
from typing import Any, Dict, List, Tuple

from apex.apps import registry
from apex.functions.call_llms import ModelConfig, call_llm
from apex.functions.deterministic_dispatcher import dispatch
from apex.functions.utils import extract_json


SYSTEM_PROMPT = """You are a project-environment designer. Given a persona, you invent the realistic professional working context for them and a starter set of digital workspace artifacts (files, emails, calendar events, docs, spreadsheets) that this person already has on Day 0 of being observed.

You MUST output strictly valid JSON, no commentary, no markdown fences.
"""


USER_PROMPT_TEMPLATE = """## Persona
{persona}

## Available applications and their tools
You will populate the persona's workspace by emitting *seed tool calls* against these applications. Use only these tools and respect their parameter schemas.

{tool_catalog}

## Your output

Return a single JSON object with this exact structure:

{{
  "persona_context": {{
    "role": "<short job title>",
    "industry": "<industry>",
    "company": "<fictional but plausible company name>",
    "current_project": "<one-sentence summary of the current project>",
    "phase": "<which phase the project is in>",
    "key_stakeholders": [
      {{"name": "...", "role": "...", "email": "..."}},
      ...
    ],
    "today_date": "<ISO date like 2025-09-15>"
  }},
  "seed_mutations": [
    {{"tool_name": "<one of the tool names above>", "args": {{...}}}},
    ...
  ]
}}

Rules:
- Emit between 8 and 16 seed_mutations spanning AT LEAST 4 of the 5 applications.
- Seed artifacts must be self-consistent (e.g. an email may reference a file path that you also created via fs_write_file; a calendar invite may mention a doc you created).
- Use realistic, professional content; no placeholders like "TBD" or "lorem ipsum".
- Stakeholder emails should be plausible and consistent with the company name.
- File paths must be absolute (start with '/') and grouped under a sensible project root such as '/projects/<project-slug>/'.
- Do NOT emit destructive (delete) operations during bootstrap.
- Output ONLY the JSON object, nothing else.
"""


def _format_tool_catalog() -> str:
    """Produce a compact prompt-friendly listing of every app's tools."""
    lines: List[str] = []
    for app_name, module in registry.APPS.items():
        lines.append(f"### App: {app_name}")
        for schema in module.tool_schemas():
            fn = schema["function"]
            params = fn.get("parameters", {}).get("properties", {})
            required = fn.get("parameters", {}).get("required", [])
            param_bits = []
            for p, spec in params.items():
                star = "*" if p in required else ""
                param_bits.append(f"{p}{star}: {spec.get('type', 'any')}")
            lines.append(f"- {fn['name']}({', '.join(param_bits)}) — {fn.get('description', '')}")
        lines.append("")
    return "\n".join(lines)


def bootstrap_world(persona: str, cfg: ModelConfig) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any]]:
    """Bootstrap a fresh world for ``persona``.

    Returns ``(persona_context, world, bootstrap_log)``. ``bootstrap_log``
    contains the raw LLM reply and per-seed-mutation execution results — useful
    for debugging early dataset runs.
    """
    user_prompt = USER_PROMPT_TEMPLATE.format(
        persona=persona.strip(),
        tool_catalog=_format_tool_catalog(),
    )
    raw_reply = call_llm(SYSTEM_PROMPT, user_prompt, cfg)
    parsed = extract_json(raw_reply)

    bootstrap_log: Dict[str, Any] = {
        "llm_reply": raw_reply,
        "parsed_ok": parsed is not None,
        "executions": [],
    }

    if not isinstance(parsed, dict):
        raise ValueError(f"bootstrap_world: LLM did not return a JSON object. Reply: {raw_reply[:500]!r}")

    persona_context = parsed.get("persona_context") or {}
    seed_mutations = parsed.get("seed_mutations") or []
    if not isinstance(seed_mutations, list):
        seed_mutations = []

    world = registry.initial_world()
    for i, m in enumerate(seed_mutations, 1):
        if not isinstance(m, dict):
            bootstrap_log["executions"].append({"step": i, "ok": False, "reason": "not_a_dict"})
            continue
        name = m.get("tool_name") or m.get("name")
        args = m.get("args") if m.get("args") is not None else m.get("arguments") or {}
        if not name:
            bootstrap_log["executions"].append({"step": i, "ok": False, "reason": "missing_tool_name"})
            continue
        result, world = dispatch(name, args, world)
        bootstrap_log["executions"].append({
            "step": i,
            "tool_name": name,
            "ok": bool(result.get("ok", False)),
            "result": result,
        })

    return persona_context, world, bootstrap_log
