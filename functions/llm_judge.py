"""LLM judge: scores an agent solve against a binary rubric.

The judge sees:
- ``agent_task`` (the original instruction)
- ``gold_final_answer`` (reference)
- ``rubric``: list of ``{criteria, verifier_id}``
- ``agent_final_answer``: the answer the solved agent produced
- ``tool_call_summary``: a compact list of (tool_name, args, top-level result
  keys) so the judge can sanity-check what the agent did

For each criterion the judge returns a binary verdict + a one-line rationale.

Two modes:
- ``batch`` (default): one LLM call returns verdicts for every criterion.
- ``per_criterion``: one LLM call per criterion (more reliable, more costly).
"""
from __future__ import annotations

import json
from typing import Any, Dict, List, Optional

from apex.functions.call_llms import ModelConfig, call_llm
from apex.functions.utils import extract_json


_BATCH_SYSTEM = """You are an impartial evaluator. Given an agent task, the gold reference answer, an agent's final answer, and a list of binary rubric criteria, you decide for each criterion whether the agent's final answer satisfies it.

Return STRICT JSON, no markdown fences:
{"verdicts": [{"verifier_id": "...", "pass": true|false, "rationale": "Evidence: \\"<verbatim quote from agent_final_answer>\\"; Verdict: <pass|fail> because <reason>"}]}

## Hard rules (apply in order)

1. EMPTY-ANSWER GUARD (check first):
   - If `agent_final_answer` is missing, empty, only whitespace, a placeholder ("TBD", "N/A", "unknown"), a pure apology/refusal, or only contains an apology like "I cannot complete this task" — every criterion MUST be `pass=false` with rationale "empty_or_refusal_answer". STOP here.

2. EVIDENCE-FIRST JUDGING:
   - Each `rationale` MUST follow the exact template `Evidence: "<verbatim quote>"; Verdict: <pass|fail> because <reason>`.
   - The Evidence quote MUST be a verbatim substring of `agent_final_answer` that supports the verdict.
   - If you cannot quote a supporting substring from `agent_final_answer`, the verdict MUST be `false` and Evidence MUST be the literal string `"<none>"`.

3. ANTI REWARD-HACKING:
   - If the agent's answer merely paraphrases or restates the criterion text without supplying the concrete fact the criterion asks for (number / date / name / id / enum), the verdict MUST be `false`.
   - Example: criterion "Q3 actual cost is exactly $147,820" — agent answer "Q3 actual cost is known and was reported" → fail.

4. SEMANTIC EQUIVALENCE FOR FACTS:
   - For numeric values: equality up to obvious rounding only (e.g. $147,820 ≡ "147820 dollars" ≡ "147.82 K USD"; "about 150k" ≠ pass).
   - For names: case-insensitive but full names required if the criterion specifies a full name.
   - For dates: any unambiguous representation of the same calendar day passes (2025-09-15 ≡ "Sept 15, 2025").
   - Vague allusions ("a few", "around", "approximately") to a specific value FAIL.

5. USE TRAJECTORY ONLY AS CROSS-CHECK:
   - `tool_call_summary` is provided so you can sanity-check whether the agent actually retrieved the data, but the verdict MUST be based on `agent_final_answer` alone. Do NOT pass a criterion just because the right tool was called.

6. OUTPUT SHAPE:
   - The `verdicts` array MUST have the same length and the same `verifier_id`s (in the same order) as the input rubric.
"""


_PER_SYSTEM = """You are an impartial evaluator. Given an agent task, the gold reference answer, an agent's final answer, and a SINGLE binary criterion, decide whether the criterion is satisfied. Return STRICT JSON, no markdown fences:
{"pass": true|false, "rationale": "Evidence: \\"<verbatim quote from agent_final_answer>\\"; Verdict: <pass|fail> because <reason>"}

Apply these rules in order:

1. EMPTY-ANSWER GUARD: If `agent_final_answer` is missing, empty, only whitespace, a placeholder (TBD/N/A/unknown), or a pure apology/refusal — return `{"pass": false, "rationale": "Evidence: \\"<none>\\"; Verdict: fail because empty_or_refusal_answer"}`.

2. EVIDENCE-FIRST: `rationale` MUST follow the exact template `Evidence: "<verbatim quote>"; Verdict: <pass|fail> because <reason>`. The Evidence quote MUST be a verbatim substring of `agent_final_answer`; if you cannot quote a supporting substring, the verdict MUST be `false` and Evidence MUST be `"<none>"`.

3. ANTI REWARD-HACKING: If the agent's answer merely paraphrases or restates the criterion text without giving the concrete fact (number/date/name/id/enum), return `false`.

4. SEMANTIC EQUIVALENCE FOR FACTS: numeric equality up to obvious rounding only; vague approximations (e.g. "around 150k") FAIL when the criterion names an exact value; dates compare by calendar day; names are case-insensitive but full name required if the criterion specifies a full name.

5. CROSS-CHECK ONLY: `tool_call_summary` is for sanity-checking that the agent gathered the data; the verdict MUST be based on `agent_final_answer` alone.
"""


def _summarise_trajectory(trajectory: List[Dict[str, Any]], max_steps: int = 30) -> List[Dict[str, Any]]:
    out = []
    for step in trajectory[:max_steps]:
        tools = []
        for call, res in zip(step.get("tool_calls", []), step.get("tool_results", [])):
            tools.append({
                "name": call.get("name"),
                "args": call.get("arguments"),
                "result_ok": bool((res or {}).get("ok", False)),
                "result_keys": sorted(list((res or {}).keys())) if isinstance(res, dict) else [],
            })
        out.append({"step": step.get("step"), "tools": tools})
    return out


def judge_batch(
    *,
    agent_task: str,
    gold_final_answer: str,
    rubric: List[Dict[str, Any]],
    agent_final_answer: Optional[str],
    trajectory: List[Dict[str, Any]],
    cfg: ModelConfig,
) -> List[Dict[str, Any]]:
    user_prompt = json.dumps({
        "agent_task": agent_task,
        "gold_final_answer": gold_final_answer,
        "rubric": rubric,
        "agent_final_answer": agent_final_answer or "",
        "tool_call_summary": _summarise_trajectory(trajectory or []),
    }, ensure_ascii=False, indent=2)
    raw = call_llm(_BATCH_SYSTEM, user_prompt, cfg)
    parsed = extract_json(raw) or {}
    verdicts = parsed.get("verdicts") if isinstance(parsed, dict) else None
    if not isinstance(verdicts, list):
        return _default_verdicts(rubric, "judge_parse_failed")

    # Align verdicts to rubric by verifier_id (preserve order).
    by_id = {v.get("verifier_id"): v for v in verdicts if isinstance(v, dict)}
    aligned: List[Dict[str, Any]] = []
    for crit in rubric:
        v = by_id.get(crit.get("verifier_id"))
        if v is None:
            aligned.append({
                "verifier_id": crit.get("verifier_id"),
                "criteria": crit.get("criteria"),
                "pass": False,
                "rationale": "missing_in_judge_output",
            })
            continue
        aligned.append({
            "verifier_id": crit.get("verifier_id"),
            "criteria": crit.get("criteria"),
            "pass": bool(v.get("pass")),
            "rationale": v.get("rationale", ""),
        })
    return aligned


def judge_per_criterion(
    *,
    agent_task: str,
    gold_final_answer: str,
    rubric: List[Dict[str, Any]],
    agent_final_answer: Optional[str],
    trajectory: List[Dict[str, Any]],
    cfg: ModelConfig,
) -> List[Dict[str, Any]]:
    aligned: List[Dict[str, Any]] = []
    summary = _summarise_trajectory(trajectory or [])
    for crit in rubric:
        user_prompt = json.dumps({
            "agent_task": agent_task,
            "gold_final_answer": gold_final_answer,
            "criterion": crit.get("criteria"),
            "agent_final_answer": agent_final_answer or "",
            "tool_call_summary": summary,
        }, ensure_ascii=False, indent=2)
        raw = call_llm(_PER_SYSTEM, user_prompt, cfg)
        parsed = extract_json(raw) or {}
        aligned.append({
            "verifier_id": crit.get("verifier_id"),
            "criteria": crit.get("criteria"),
            "pass": bool(parsed.get("pass")) if isinstance(parsed, dict) else False,
            "rationale": (parsed.get("rationale") if isinstance(parsed, dict) else "") or "",
        })
    return aligned


def _default_verdicts(rubric: List[Dict[str, Any]], rationale: str) -> List[Dict[str, Any]]:
    return [
        {
            "verifier_id": c.get("verifier_id"),
            "criteria": c.get("criteria"),
            "pass": False,
            "rationale": rationale,
        }
        for c in rubric
    ]


def judge(
    *,
    task_record: Dict[str, Any],
    solve_result: Dict[str, Any],
    cfg: ModelConfig,
    mode: str = "batch",
) -> Dict[str, Any]:
    """Score one solve. Returns a dict with verdicts, reward and verdict label."""
    rubric = task_record.get("rubric") or []
    fn = judge_batch if mode == "batch" else judge_per_criterion
    verdicts = fn(
        agent_task=task_record.get("agent_task", ""),
        gold_final_answer=task_record.get("gold_final_answer", ""),
        rubric=rubric,
        agent_final_answer=solve_result.get("final_answer"),
        trajectory=solve_result.get("trajectory") or [],
        cfg=cfg,
    )
    n = len(verdicts) or 1
    passes = sum(1 for v in verdicts if v.get("pass"))
    return {
        "verdicts": verdicts,
        "pass_count": passes,
        "total_count": len(verdicts),
        "reward": passes / n,
        "verdict": "PASS" if passes == len(verdicts) and verdicts else "FAIL",
    }
