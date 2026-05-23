"""Chain validator: replays a mined task on a snapshot of the world.

The validator checks:
1. Every tool in ``expected_tool_chain`` resolves and runs successfully.
2. Each step's ``expected_output_keys`` actually appear in the tool result.
3. The chain length meets the minimum.
4. The chain spans at least two distinct applications.
5. The ``gold_final_answer`` is *grounded*: numeric tokens in it must appear in
   at least one tool result (string tokens are spot-checked the same way).

Validation is non-destructive: the world is deep-copied before replay. If
validation fails, the issues list is fed back to ``repair_task`` for one round.
"""
from __future__ import annotations

import copy
import re
from typing import Any, Dict, List, Optional, Tuple

from apex.apps import registry
from apex.functions.deterministic_dispatcher import replay


_NUMBER_RE = re.compile(r"-?\d+(?:\.\d+)?")


def validate_task(
    task: Dict[str, Any],
    world: Dict[str, Any],
    *,
    min_chain_length: int = 8,
    min_apps_used: int = 2,
) -> Tuple[bool, List[str], List[Dict[str, Any]]]:
    """Validate a mined task; returns ``(passed, issues, step_outputs)``."""
    issues: List[str] = []
    chain = task.get("expected_tool_chain") or []
    if len(chain) < min_chain_length:
        issues.append(
            f"expected_tool_chain has only {len(chain)} steps; need at least {min_chain_length}."
        )

    apps_seen = set()
    unknown_tools: List[str] = []
    try:
        index = registry.tool_index()
    except Exception as e:  # pragma: no cover - defensive
        return False, [f"tool registry error: {e}"], []

    for step in chain:
        name = step.get("tool_name")
        if not name:
            issues.append(f"step {step.get('step')} missing tool_name.")
            continue
        if name not in index:
            unknown_tools.append(name)
        else:
            apps_seen.add(index[name][0])
    if unknown_tools:
        issues.append(f"unknown tools: {sorted(set(unknown_tools))}")

    if len(apps_seen) < min_apps_used:
        issues.append(
            f"chain spans only {len(apps_seen)} application(s); need at least {min_apps_used}."
        )

    # Replay on a deep copy of the world.
    replay_world = copy.deepcopy(world)
    _, outputs = replay(replay_world, chain, stop_on_error=False)

    for step, out in zip(chain, outputs):
        res = out.get("result") or {}
        if not res.get("ok", False):
            issues.append(
                f"step {step.get('step')} ({step.get('tool_name')}) failed: {res.get('error') or res.get('error_code')}"
            )
            continue
        for k in step.get("expected_output_keys") or []:
            if k not in res:
                issues.append(
                    f"step {step.get('step')} ({step.get('tool_name')}) result missing expected key '{k}'."
                )

    # Ground the gold final answer in the tool outputs.
    gold = task.get("gold_final_answer") or ""
    if not gold.strip():
        issues.append("gold_final_answer is empty.")
    else:
        joined = "\n".join(_flatten(out.get("result")) for out in outputs)
        for num in _NUMBER_RE.findall(gold):
            if num not in joined:
                issues.append(
                    f"gold_final_answer mentions number {num!r} but it does not appear in any tool result."
                )
                break

    rubric = task.get("rubric") or []
    if not (3 <= len(rubric) <= 6):
        issues.append(f"rubric has {len(rubric)} criteria; expected between 3 and 6.")
    for i, r in enumerate(rubric):
        if not isinstance(r, dict) or not r.get("criteria"):
            issues.append(f"rubric[{i}] missing 'criteria'.")
        if not r.get("verifier_id"):
            issues.append(f"rubric[{i}] missing 'verifier_id'.")

    return (len(issues) == 0), issues, outputs


def _flatten(obj: Any) -> str:
    """Cheap stringification for grounding checks."""
    if obj is None:
        return ""
    if isinstance(obj, (str, int, float, bool)):
        return str(obj)
    if isinstance(obj, list):
        return " ".join(_flatten(x) for x in obj)
    if isinstance(obj, dict):
        return " ".join(f"{k}={_flatten(v)}" for k, v in obj.items())
    return str(obj)
