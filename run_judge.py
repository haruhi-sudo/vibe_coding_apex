"""APEX LLM-judge entry point.

Walks ``<solves_dir>/<persona_id>/<task_id>/[rep_<n>/]solution.json`` produced
by :mod:`apex.run_solve`, re-attaches the matching task record from
``tasks_dir`` (so the gold answer and rubric travel with the verdict), and
asks the LLM judge to score each rubric criterion.

For each solve we write::

    <output_root>/<persona_id>/<task_id>/[rep_<n>/]rubric_result.json

containing the per-criterion verdicts, pass count, reward, and overall verdict
("PASS" iff every criterion passes).

Usage::

    python -m apex.run_judge --config apex/configs/apex_judge.yaml
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

import yaml

# Allow ``python apex/run_judge.py`` direct invocation.
_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from apex.functions.call_llms import ModelConfig
from apex.functions.env_loader import load_apex_env
from apex.functions.llm_judge import judge


_LOG_LOCK = threading.Lock()


def _load_processed(path: str) -> Set[Tuple[str, str, str]]:
    if not os.path.exists(path):
        return set()
    done: Set[Tuple[str, str, str]] = set()
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            pid = row.get("persona_id")
            tid = row.get("task_id")
            rep = str(row.get("repeat_key", ""))
            if pid and tid:
                done.add((pid, tid, rep))
    return done


def _mark_processed(path: str, persona_id: str, task_id: str, repeat_key: str,
                    info: Dict[str, Any]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with _LOG_LOCK:
        with open(path, "a", encoding="utf-8") as f:
            row = {
                "persona_id": persona_id,
                "task_id": task_id,
                "repeat_key": repeat_key,
                "info": info,
            }
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def _write_json(path: str, obj: Any) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def _load_task_index(tasks_dir: Optional[str]) -> Dict[Tuple[str, str], Dict[str, Any]]:
    """Map ``(persona_id, task_id) -> task_record`` so we can attach gold + rubric."""
    index: Dict[Tuple[str, str], Dict[str, Any]] = {}
    if not tasks_dir or not os.path.isdir(tasks_dir):
        return index
    for persona_id in sorted(os.listdir(tasks_dir)):
        persona_dir = os.path.join(tasks_dir, persona_id)
        tasks_path = os.path.join(persona_dir, "tasks.jsonl")
        if not os.path.isfile(tasks_path):
            continue
        with open(tasks_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                tid = rec.get("id") or rec.get("task_id")
                if tid:
                    index[(persona_id, tid)] = rec
    return index


def _iter_solutions(solves_dir: str, max_n: int) -> Iterable[Tuple[str, str, str, str]]:
    """Yield ``(persona_id, task_id, repeat_key, solution_path)`` quadruples.

    ``repeat_key`` is ``""`` when no per-repeat subdirectory is present.
    """
    if not os.path.isdir(solves_dir):
        return
    count = 0
    for persona_id in sorted(os.listdir(solves_dir)):
        persona_dir = os.path.join(solves_dir, persona_id)
        if not os.path.isdir(persona_dir):
            continue
        for task_id in sorted(os.listdir(persona_dir)):
            task_dir = os.path.join(persona_dir, task_id)
            if not os.path.isdir(task_dir):
                continue
            # Either solution.json lives directly here, or under rep_<n>/.
            direct = os.path.join(task_dir, "solution.json")
            if os.path.isfile(direct):
                yield persona_id, task_id, "", direct
                count += 1
                if count >= max_n:
                    return
                continue
            for rep_name in sorted(os.listdir(task_dir)):
                rep_dir = os.path.join(task_dir, rep_name)
                rep_sol = os.path.join(rep_dir, "solution.json")
                if os.path.isfile(rep_sol):
                    yield persona_id, task_id, rep_name, rep_sol
                    count += 1
                    if count >= max_n:
                        return


def _build_cfg(step_cfg: Dict[str, Any], api_configs: Dict[str, Any]) -> ModelConfig:
    return ModelConfig.from_step(step_cfg, api_configs)


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="apex/configs/apex_judge.yaml")
    parser.add_argument("--tasks-dir", default=None,
                        help="Override task-record source (defaults to "
                             "apex/outputs/data; needed to attach gold+rubric "
                             "if missing from solution.json).")
    args = parser.parse_args(argv)

    load_apex_env()

    with open(args.config, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    api_configs = config["api_configs"]
    judge_cfg = _build_cfg(config["step_models"]["JudgeAgent"], api_configs)

    max_workers = int(config["processing"]["max_workers"])
    max_solves = int(config["processing"]["max_solves"])
    mode = config["judge"].get("mode", "batch")

    solves_dir = config["paths"]["solves_dir"]
    out_root = config["paths"]["output_root"]
    processed_path = config["paths"]["already_processed_path"]
    tasks_dir = args.tasks_dir or config["paths"].get("tasks_dir", "apex/outputs/data")
    os.makedirs(out_root, exist_ok=True)

    already_done = _load_processed(processed_path)
    task_index = _load_task_index(tasks_dir)

    jobs: List[Tuple[str, str, str, str]] = []
    for persona_id, task_id, rep_key, sol_path in _iter_solutions(solves_dir, max_solves):
        if (persona_id, task_id, rep_key) in already_done:
            continue
        jobs.append((persona_id, task_id, rep_key, sol_path))

    print(f"[apex/judge] {len(jobs)} solve(s) to score "
          f"(already done: {len(already_done)})")

    def _run_one(persona_id: str, task_id: str, repeat_key: str, sol_path: str) -> Dict[str, Any]:
        out_dir = os.path.join(out_root, persona_id, task_id)
        if repeat_key:
            out_dir = os.path.join(out_dir, repeat_key)
        try:
            with open(sol_path, "r", encoding="utf-8") as f:
                solution = json.load(f)
            task_record = task_index.get((persona_id, task_id))
            if task_record is None:
                # Fall back to fields embedded in solution.json itself.
                task_record = {
                    "agent_task": solution.get("agent_task"),
                    "gold_final_answer": solution.get("gold_final_answer"),
                    "rubric": solution.get("rubric") or [],
                }

            verdict = judge(
                task_record=task_record,
                solve_result={
                    "final_answer": solution.get("final_answer"),
                    "trajectory": solution.get("trajectory") or [],
                },
                cfg=judge_cfg,
                mode=mode,
            )
            payload = {
                "persona_id": persona_id,
                "task_id": task_id,
                "repeat_key": repeat_key,
                "agent_task": task_record.get("agent_task"),
                "gold_final_answer": task_record.get("gold_final_answer"),
                "agent_final_answer": solution.get("final_answer"),
                "rubric": task_record.get("rubric"),
                **verdict,
            }
            _write_json(os.path.join(out_dir, "rubric_result.json"), payload)
            info = {
                "ok": True,
                "verdict": verdict.get("verdict"),
                "reward": verdict.get("reward"),
                "pass_count": verdict.get("pass_count"),
                "total_count": verdict.get("total_count"),
            }
        except Exception as exc:
            os.makedirs(out_dir, exist_ok=True)
            _write_json(os.path.join(out_dir, "judge_error.json"), {
                "error": str(exc),
                "traceback": traceback.format_exc(),
            })
            info = {"ok": False, "error": str(exc)}
        _mark_processed(processed_path, persona_id, task_id, repeat_key, info)
        return {"persona_id": persona_id, "task_id": task_id,
                "repeat_key": repeat_key, **info}

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = [pool.submit(_run_one, p, t, r, s) for p, t, r, s in jobs]
        for fut in as_completed(futures):
            info = fut.result()
            print(f"[apex/judge] done {info.get('persona_id')}/{info.get('task_id')}"
                  f" rep={info.get('repeat_key') or '-'} verdict={info.get('verdict')}"
                  f" reward={info.get('reward')}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
