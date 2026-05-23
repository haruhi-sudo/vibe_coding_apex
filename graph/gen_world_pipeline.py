"""End-to-end world+task generation pipeline for a single persona.

Although the plan calls this a LangGraph, the loop here is trivially linear
(bootstrap, then K independent rounds of workday + task-mining), so we keep
it as a plain Python orchestrator. This avoids LangGraph state-passing
overhead and keeps the control flow obvious.

Outputs (per persona, under ``out_root/<persona_id>/``):
- ``bootstrap.json``          — persona context + bootstrap log
- ``world_day_<n>.json``      — world snapshot after each workday
- ``workday_<n>.json``        — workday narrative + mutations + diff
- ``tasks.jsonl``             — one JSON task per successfully mined+validated task
- ``rejected_tasks.jsonl``    — failed task drafts with validation issues
"""
from __future__ import annotations

import copy
import json
import os
import traceback
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from apex.functions.call_llms import ModelConfig
from apex.functions.world_bootstrap import bootstrap_world
from apex.functions.workday_simulator import simulate_workday
from apex.functions.task_miner import mine_task, repair_task
from apex.functions.chain_validator import validate_task


@dataclass
class GenConfig:
    workday_rounds: int = 5
    tasks_per_round: int = 3
    min_chain_length: int = 8
    min_apps_used: int = 2
    workday_min_mutations: int = 6
    workday_max_mutations: int = 14
    enable_repair: bool = True


def _write_json(path: str, obj: Any) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def _append_jsonl(path: str, obj: Any) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(obj, ensure_ascii=False) + "\n")


def generate_for_persona(
    *,
    persona_id: str,
    persona: str,
    out_root: str,
    bootstrap_cfg: ModelConfig,
    workday_cfg: ModelConfig,
    task_cfg: ModelConfig,
    gen_cfg: GenConfig,
) -> Dict[str, Any]:
    """Run the full data-gen pipeline for a single persona; return a summary dict."""
    persona_dir = os.path.join(out_root, persona_id)
    os.makedirs(persona_dir, exist_ok=True)
    tasks_path = os.path.join(persona_dir, "tasks.jsonl")
    rejected_path = os.path.join(persona_dir, "rejected_tasks.jsonl")

    # ---- Bootstrap ---------------------------------------------------------
    try:
        persona_context, world, bootstrap_log = bootstrap_world(persona, bootstrap_cfg)
    except Exception as exc:
        _write_json(os.path.join(persona_dir, "bootstrap_error.json"), {
            "error": str(exc),
            "traceback": traceback.format_exc(),
        })
        return {"persona_id": persona_id, "ok": False, "stage": "bootstrap", "error": str(exc)}

    _write_json(os.path.join(persona_dir, "bootstrap.json"), {
        "persona": persona,
        "persona_context": persona_context,
        "bootstrap_log": bootstrap_log,
    })
    _write_json(os.path.join(persona_dir, "world_day_0.json"), world)

    summary: Dict[str, Any] = {
        "persona_id": persona_id,
        "ok": True,
        "workdays": [],
        "tasks_accepted": 0,
        "tasks_rejected": 0,
    }

    previous_summary = ""

    # ---- Loop over workdays ------------------------------------------------
    for day in range(1, gen_cfg.workday_rounds + 1):
        try:
            world, mutations, day_summary, diff = simulate_workday(
                persona_context, world, workday_cfg,
                day_index=day,
                previous_summary=previous_summary,
                min_mutations=gen_cfg.workday_min_mutations,
                max_mutations=gen_cfg.workday_max_mutations,
            )
        except Exception as exc:
            summary["workdays"].append({"day": day, "ok": False, "error": str(exc)})
            continue

        previous_summary = day_summary
        _write_json(os.path.join(persona_dir, f"workday_{day}.json"), {
            "day": day,
            "narrative": day_summary,
            "mutations": mutations,
            "diff": diff,
        })
        _write_json(os.path.join(persona_dir, f"world_day_{day}.json"), world)

        day_accepted = 0
        for t_idx in range(1, gen_cfg.tasks_per_round + 1):
            task, raw_reply = mine_task(
                persona_context, world, diff, task_cfg,
                min_chain_length=gen_cfg.min_chain_length,
            )
            if task is None:
                _append_jsonl(rejected_path, {
                    "day": day, "attempt": t_idx,
                    "reason": "parse_failed",
                    "raw_reply": raw_reply,
                })
                summary["tasks_rejected"] += 1
                continue

            passed, issues, step_outputs = validate_task(
                task, world,
                min_chain_length=gen_cfg.min_chain_length,
                min_apps_used=gen_cfg.min_apps_used,
            )

            if not passed and gen_cfg.enable_repair:
                repaired, raw_repair = repair_task(
                    task, issues, persona_context, world, task_cfg,
                    min_chain_length=gen_cfg.min_chain_length,
                )
                if repaired is not None:
                    task = repaired
                    passed, issues, step_outputs = validate_task(
                        task, world,
                        min_chain_length=gen_cfg.min_chain_length,
                        min_apps_used=gen_cfg.min_apps_used,
                    )

            if not passed:
                _append_jsonl(rejected_path, {
                    "day": day, "attempt": t_idx,
                    "issues": issues,
                    "task": task,
                })
                summary["tasks_rejected"] += 1
                continue

            task_id = f"{persona_id}-d{day}-t{t_idx}"
            record = {
                "id": task_id,
                "persona_id": persona_id,
                "day": day,
                "persona_context": persona_context,
                "world": world,  # snapshot at the moment of mining
                "agent_task": task["agent_task"],
                "expected_tool_chain": task["expected_tool_chain"],
                "gold_final_answer": task["gold_final_answer"],
                "rubric": task["rubric"],
                "replay_step_outputs": step_outputs,
            }
            _append_jsonl(tasks_path, record)
            day_accepted += 1
            summary["tasks_accepted"] += 1

        summary["workdays"].append({
            "day": day,
            "ok": True,
            "mutations": len(mutations),
            "tasks_accepted": day_accepted,
        })

    _write_json(os.path.join(persona_dir, "summary.json"), summary)
    return summary
