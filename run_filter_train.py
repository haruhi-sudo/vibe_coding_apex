"""APEX training-data filter.

Walks ``<judged_dir>/<persona_id>/<task_id>/[rep_<n>/]rubric_result.json``,
keeps the solves whose rubric reward meets ``--min-reward`` (default 1.0 =
"all criteria PASS"), pairs each with the original chat trajectory from
``<solves_dir>/<persona_id>/<task_id>/[rep_<n>/]messages.json``, and emits a
single training jsonl::

    {
      "id": "<persona_id>/<task_id>[/<rep>]",
      "persona_id": "...",
      "task_id": "...",
      "reward": 1.0,
      "verdict": "PASS",
      "agent_task": "...",
      "gold_final_answer": "...",
      "messages": [ {role, content}, ... ]   # full chat history
    }

Usage::

    python -m apex.run_filter_train \
        --judged-dir apex/outputs/judged \
        --solves-dir apex/outputs/solves \
        --output apex/outputs/train/apex_sft.jsonl \
        --min-reward 1.0
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any, Dict, Iterable, List, Optional, Tuple

# Allow ``python apex/run_filter_train.py`` direct invocation.
_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from apex.functions.env_loader import load_apex_env


def _iter_judged(judged_dir: str) -> Iterable[Tuple[str, str, str, str]]:
    """Yield ``(persona_id, task_id, repeat_key, rubric_path)`` quadruples."""
    if not os.path.isdir(judged_dir):
        return
    for persona_id in sorted(os.listdir(judged_dir)):
        persona_dir = os.path.join(judged_dir, persona_id)
        if not os.path.isdir(persona_dir):
            continue
        for task_id in sorted(os.listdir(persona_dir)):
            task_dir = os.path.join(persona_dir, task_id)
            if not os.path.isdir(task_dir):
                continue
            direct = os.path.join(task_dir, "rubric_result.json")
            if os.path.isfile(direct):
                yield persona_id, task_id, "", direct
                continue
            for rep_name in sorted(os.listdir(task_dir)):
                rep_dir = os.path.join(task_dir, rep_name)
                rep_path = os.path.join(rep_dir, "rubric_result.json")
                if os.path.isfile(rep_path):
                    yield persona_id, task_id, rep_name, rep_path


def _load_messages(solves_dir: str, persona_id: str, task_id: str,
                   repeat_key: str) -> Optional[List[Dict[str, Any]]]:
    base = os.path.join(solves_dir, persona_id, task_id)
    if repeat_key:
        base = os.path.join(base, repeat_key)
    msg_path = os.path.join(base, "messages.json")
    if not os.path.isfile(msg_path):
        return None
    try:
        with open(msg_path, "r", encoding="utf-8") as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError):
        return None


def _load_solution(solves_dir: str, persona_id: str, task_id: str,
                   repeat_key: str) -> Optional[Dict[str, Any]]:
    base = os.path.join(solves_dir, persona_id, task_id)
    if repeat_key:
        base = os.path.join(base, repeat_key)
    sol_path = os.path.join(base, "solution.json")
    if not os.path.isfile(sol_path):
        return None
    try:
        with open(sol_path, "r", encoding="utf-8") as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError):
        return None


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--judged-dir", default="apex/outputs/judged")
    parser.add_argument("--solves-dir", default="apex/outputs/solves")
    parser.add_argument("--output", default="apex/outputs/train/apex_sft.jsonl")
    parser.add_argument(
        "--min-reward",
        type=float,
        default=1.0,
        help="Keep solves whose reward >= this value (default 1.0 = all PASS).",
    )
    parser.add_argument(
        "--require-final-answer",
        action="store_true",
        default=True,
        help="Drop samples with empty final_answer.",
    )
    parser.add_argument(
        "--include-failed",
        action="store_true",
        default=False,
        help="Also include samples below the reward threshold (with a marker).",
    )
    args = parser.parse_args(argv)

    load_apex_env()

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)

    kept = 0
    dropped = 0
    total = 0
    with open(args.output, "w", encoding="utf-8") as out_f:
        for persona_id, task_id, rep_key, rubric_path in _iter_judged(args.judged_dir):
            total += 1
            try:
                with open(rubric_path, "r", encoding="utf-8") as rf:
                    rubric_result = json.load(rf)
            except (OSError, json.JSONDecodeError):
                dropped += 1
                continue

            reward = float(rubric_result.get("reward") or 0.0)
            verdict = rubric_result.get("verdict") or "FAIL"
            if not args.include_failed and reward < args.min_reward:
                dropped += 1
                continue

            messages = _load_messages(args.solves_dir, persona_id, task_id, rep_key)
            if messages is None:
                dropped += 1
                continue

            solution = _load_solution(args.solves_dir, persona_id, task_id, rep_key) or {}
            if args.require_final_answer and not (solution.get("final_answer") or "").strip():
                dropped += 1
                continue

            sample_id = f"{persona_id}/{task_id}" + (f"/{rep_key}" if rep_key else "")
            sample = {
                "id": sample_id,
                "persona_id": persona_id,
                "task_id": task_id,
                "repeat_key": rep_key,
                "reward": reward,
                "verdict": verdict,
                "pass_count": rubric_result.get("pass_count"),
                "total_count": rubric_result.get("total_count"),
                "agent_task": rubric_result.get("agent_task"),
                "gold_final_answer": rubric_result.get("gold_final_answer"),
                "agent_final_answer": solution.get("final_answer"),
                "step_count": solution.get("step_count"),
                "messages": messages,
            }
            out_f.write(json.dumps(sample, ensure_ascii=False) + "\n")
            kept += 1

    print(f"[apex/filter] scanned={total} kept={kept} dropped={dropped} "
          f"(min_reward={args.min_reward}, include_failed={args.include_failed})")
    print(f"[apex/filter] wrote -> {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
