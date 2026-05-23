"""Task miner.

Given the current world (built up by bootstrap + workdays), generate a
long-horizon agent task whose answer can be mechanically derived from the
world via a sequence of tool calls.

Each generated task includes:
- ``agent_task``: a single natural-language instruction (terse on the surface,
  long on execution -- mirroring the APEX KVUE example).
- ``expected_tool_chain``: a deterministic sequence of tool calls the gold
  agent would issue, plus the ``expected_output_keys`` that the workflow
  hinges on (the chain validator later checks these surface in the actual
  tool result).
- ``gold_final_answer``: the ideal final natural-language answer.
- ``rubric``: binary criteria in the APEX shape
  (``{"criteria": "...", "verifier_id": "ver_<uuid>"}``), 3-6 items.

When chain validation fails, the validator can call back into
:func:`repair_task` to give the LLM a chance to fix the chain (one round).
"""
from __future__ import annotations

import json
import uuid
from typing import Any, Dict, List, Optional, Tuple

from apex.functions.call_llms import ModelConfig, call_llm
from apex.functions.utils import extract_json, world_summary
from apex.functions.world_bootstrap import _format_tool_catalog


SYSTEM_PROMPT = """You design long-horizon agent benchmark tasks in the style of APEX. Given a richly populated digital workspace (file system, email, calendar, docs, sheets) belonging to a working professional, you mine a task that:

- Looks short on the surface but requires the agent to inspect MANY artifacts (files, emails, sheets) to answer correctly.
- Has a single, verifiable final answer that can be derived purely from data already present in the workspace.
- Spans AT LEAST TWO different applications.
- Requires at least {min_chain_length} tool calls of careful retrieval/computation.
- Does NOT depend on the open web or on data outside the workspace.

### Hard constraints on the task surface
- The `agent_task` is what the persona would ASK in natural English. It MUST be referential, not literal:
  - Use pronoun-style references like "the budget sheet I sent to Marketing last week", "my latest 1:1 doc with Alice", "yesterday's status email about the launch".
  - NEVER paste any concrete file path, document id, email id, event id, sheet id, exact subject line, or exact cell range into `agent_task`.
  - The agent must DISCOVER those identifiers through tool calls — that is the whole point.

### Hard constraints on the answer
- `gold_final_answer` MUST contain at least ONE precisely-checkable fact: a number (with unit if relevant), a date, a proper name, an enum value, a file path/id, or an exact short string.
- Purely qualitative summaries ("the project is on track", "things are progressing") are FORBIDDEN as the answer.

### Hard constraints on the rubric
The agent will be evaluated by an LLM judge against your `rubric`. Each criterion MUST:
- be a single BINARY statement of fact that can be checked by reading the final answer alone;
- name the specific entity / number / date the answer must include;
- be independent of the other criteria (no overlap that would let one mistake fail two criteria).

GOOD rubric criteria (do this):
- "The final answer states that Q3 actual cost is exactly $147,820."
- "The final answer names Alice Chen as the meeting organizer."
- "The final answer lists exactly 3 blocked items: API auth, schema migration, vendor onboarding."

BAD rubric criteria (NEVER produce these):
- "The agent comprehensively reports project status." (not binary)
- "The agent uses the right tools." (about process, not answer)
- "The answer is helpful and clear." (subjective)
- "The answer mentions the budget." (too vague — what about the budget?)

### Forbidden weak task patterns
Do NOT mine tasks that are merely:
- "List all <X> in the workspace" (pure enumeration);
- "Count how many emails/files I have" (trivial cardinality);
- "Tell me what is in file <path>" (single-hop read, no aggregation);
- Tasks resolvable in fewer than {min_chain_length} tool calls.

Good tasks always combine AT LEAST TWO of: conditional filtering, cross-entity join, aggregation/computation, recency/precedence resolution among conflicting sources.

You MUST output strictly valid JSON. No commentary, no markdown fences.
"""


USER_PROMPT_TEMPLATE = """## Persona context
{persona_context}

## Current workspace snapshot (compact)
{world_summary}

## Detailed inspection of the most recently mutated artifacts
{recent_details}

## Available tools
{tool_catalog}

## Your output

Return strictly valid JSON of this shape:

{{
  "agent_task": "<single, concise, REFERENTIAL instruction (no literal ids/paths)>",
  "expected_tool_chain": [
    {{
      "step": 1,
      "tool_name": "<tool>",
      "args": {{...}},
      "expected_output_keys": ["<top-level keys you expect in this tool's result>"],
      "purpose": "<one-line why this step>"
    }},
    ...
  ],
  "gold_final_answer": "<ideal natural-language final answer; MUST contain at least one precise fact (number/date/name/id/enum)>",
  "rubric": [
    {{"criteria": "<binary, verifiable statement naming the specific fact the final answer must contain>"}},
    ...
  ]
}}

Rules:
- `agent_task` MUST be phrased as the persona would naturally ASK (referential references only — no literal file paths, ids, subject lines, or cell ranges).
- The `expected_tool_chain` MUST be re-playable on the CURRENT workspace as-is. Use real ids/paths only INSIDE the tool args, never inside `agent_task`.
- AT LEAST ONE step of `expected_tool_chain` must consult artifacts that are NOT in the "recently mutated" detail list above (i.e. older artifacts from earlier days). This guarantees the task spans time, not just today's diff.
- The chain MUST cross AT LEAST 2 different applications.
- 3 to 6 rubric criteria; each MUST be a single binary fact about the final answer, naming a specific value the answer must include.
- Do NOT include `verifier_id` (we will mint them).
- The final answer must be mechanically derivable from the tool results — no outside knowledge.
- Output ONLY the JSON.
"""


REPAIR_PROMPT_TEMPLATE = """The previous task you produced cannot be validated. Below are the validation issues. Please return a corrected JSON with the same shape, addressing every issue:

## Previous output
{previous_json}

## Validation issues
{issues}

## Available tools
{tool_catalog}

## Current workspace snapshot (compact)
{world_summary}

Return ONLY the corrected JSON.
"""


def _recent_details(world: Dict[str, Any], diff: Dict[str, Any], max_items: int = 6) -> str:
    """Render the most recently mutated artifacts in detail so the LLM can ground the task."""
    lines: List[str] = []

    fs_added = (diff.get("file_system") or {}).get("added") or []
    files = (world.get("file_system") or {}).get("files") or {}
    if fs_added:
        lines.append("### Recently added files")
        for path in fs_added[:max_items]:
            rec = files.get(path) or {}
            body = rec.get("content", "")
            if len(body) > 400:
                body = body[:400] + "..."
            lines.append(f"- {path}\n```\n{body}\n```")

    email_added = (diff.get("email") or {}).get("added") or []
    msgs = {m["id"]: m for m in (world.get("email") or {}).get("messages") or []}
    if email_added:
        lines.append("### Recently added emails")
        for mid in email_added[:max_items]:
            m = msgs.get(mid)
            if not m:
                continue
            body = m.get("body", "")
            if len(body) > 300:
                body = body[:300] + "..."
            lines.append(
                f"- {mid} [{m.get('folder')}] from={m.get('from')} to={m.get('to')} subject={m.get('subject')!r}\n  body: {body}"
            )

    cal_added = (diff.get("calendar") or {}).get("added") or []
    events = {e["id"]: e for e in (world.get("calendar") or {}).get("events") or []}
    if cal_added:
        lines.append("### Recently added events")
        for eid in cal_added[:max_items]:
            e = events.get(eid) or {}
            lines.append(f"- {eid} {e.get('start')} -> {e.get('end')} {e.get('title')!r}")

    doc_added = (diff.get("docs") or {}).get("added") or []
    docs = (world.get("docs") or {}).get("documents") or {}
    if doc_added:
        lines.append("### Recently added docs")
        for did in doc_added[:max_items]:
            d = docs.get(did) or {}
            secs = ", ".join(s.get("heading", "") for s in (d.get("sections") or [])[:5])
            lines.append(f"- {did} title={d.get('title')!r} sections=[{secs}]")

    sht_added = (diff.get("sheets") or {}).get("added") or []
    sheets = (world.get("sheets") or {}).get("sheets") or {}
    if sht_added:
        lines.append("### Recently added sheets")
        for sid in sht_added[:max_items]:
            s = sheets.get(sid) or {}
            cells = s.get("cells", {})
            preview = dict(list(cells.items())[:20])
            lines.append(f"- {sid} title={s.get('title')!r} cells_preview={preview}")

    return "\n".join(lines) if lines else "(no notable recent artifacts; mine from the broader snapshot above)"


def _mint_verifier_ids(rubric: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for entry in rubric or []:
        if not isinstance(entry, dict) or "criteria" not in entry:
            continue
        item = {
            "criteria": entry["criteria"],
            "verifier_id": entry.get("verifier_id") or f"ver_{uuid.uuid4().hex}",
        }
        out.append(item)
    return out


def mine_task(
    persona_context: Dict[str, Any],
    world: Dict[str, Any],
    diff: Dict[str, Any],
    cfg: ModelConfig,
    *,
    min_chain_length: int = 8,
) -> Tuple[Optional[Dict[str, Any]], str]:
    """Produce one task draft. Returns ``(task_dict_or_None, raw_llm_reply)``."""
    user_prompt = USER_PROMPT_TEMPLATE.format(
        persona_context=json.dumps(persona_context, ensure_ascii=False, indent=2),
        world_summary=json.dumps(world_summary(world), ensure_ascii=False, indent=2),
        recent_details=_recent_details(world, diff or {}),
        tool_catalog=_format_tool_catalog(),
    )
    sys_prompt = SYSTEM_PROMPT.format(min_chain_length=min_chain_length)
    raw_reply = call_llm(sys_prompt, user_prompt, cfg)
    parsed = extract_json(raw_reply)
    if not isinstance(parsed, dict):
        return None, raw_reply

    task = _normalise_task(parsed)
    return task, raw_reply


def repair_task(
    previous: Dict[str, Any],
    issues: List[str],
    persona_context: Dict[str, Any],
    world: Dict[str, Any],
    cfg: ModelConfig,
    *,
    min_chain_length: int = 8,
) -> Tuple[Optional[Dict[str, Any]], str]:
    """One-shot repair after chain validation reported issues."""
    user_prompt = REPAIR_PROMPT_TEMPLATE.format(
        previous_json=json.dumps(previous, ensure_ascii=False, indent=2),
        issues="\n".join(f"- {x}" for x in issues),
        tool_catalog=_format_tool_catalog(),
        world_summary=json.dumps(world_summary(world), ensure_ascii=False, indent=2),
    )
    sys_prompt = SYSTEM_PROMPT.format(min_chain_length=min_chain_length)
    raw_reply = call_llm(sys_prompt, user_prompt, cfg)
    parsed = extract_json(raw_reply)
    if not isinstance(parsed, dict):
        return None, raw_reply
    return _normalise_task(parsed), raw_reply


def _normalise_task(parsed: Dict[str, Any]) -> Dict[str, Any]:
    """Normalise expected_tool_chain entries and mint verifier ids."""
    chain_in = parsed.get("expected_tool_chain") or []
    chain_out: List[Dict[str, Any]] = []
    for i, step in enumerate(chain_in, 1):
        if not isinstance(step, dict):
            continue
        name = step.get("tool_name") or step.get("name")
        if not name:
            continue
        chain_out.append({
            "step": step.get("step", i),
            "tool_name": name,
            "args": step.get("args") if step.get("args") is not None else step.get("arguments") or {},
            "expected_output_keys": list(step.get("expected_output_keys") or []),
            "purpose": step.get("purpose", ""),
        })
    return {
        "agent_task": parsed.get("agent_task", "").strip(),
        "expected_tool_chain": chain_out,
        "gold_final_answer": (parsed.get("gold_final_answer") or "").strip(),
        "rubric": _mint_verifier_ids(parsed.get("rubric") or []),
    }
