"""APEX agent solver entry point.

Walks ``<tasks_dir>/<persona_id>/tasks.jsonl``, runs the LangGraph solver on
each task (optionally ``repeat_times`` per task), and stores per-task results
under ``<output_root>/<persona_id>/<task_id>/``::

    solution.json        -> {final_answer, trajectory, step_count, terminated_reason}
    final_world.json     -> world state after the agent finished
    messages.json        -> full chat history (for offline debugging)

Already-processed (persona_id, task_id, repeat_idx) tuples are tracked in
``<output_root>/_processed.jsonl`` for crash-safe resumption.

Usage::

    python -m apex.run_solve --config apex/configs/apex_solve.yaml
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Dict, Iterable, List, Set, Tuple

import yaml

# Allow ``python apex/run_solve.py`` direct invocation.
_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from apex.functions.call_llms import ModelConfig
from apex.functions.env_loader import load_apex_env
from apex.graph.solve_task import solve_task


_LOG_LOCK = threading.Lock()


def _load_processed(path: str) -> Set[Tuple[str, str, int]]:
    if not os.path.exists(path):
        return set()
    done: Set[Tuple[str, str, int]] = set()
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            pid = row.get("persona_id")
            tid = row.get("task_id")
            rep = int(row.get("repeat_idx", 0))
            if pid and tid:
                done.add((pid, tid, rep))
    return done


def _mark_processed(path: str, persona_id: str, task_id: str, repeat_idx: int,
                    info: Dict[str, Any]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with _LOG_LOCK:
        with open(path, "a", encoding="utf-8") as f:
            row = {
                "persona_id": persona_id,
                "task_id": task_id,
                "repeat_idx": repeat_idx,
                "info": info,
            }
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def _write_json(path: str, obj: Any) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def _iter_tasks(tasks_dir: str, max_tasks: int) -> Iterable[Tuple[str, Dict[str, Any]]]:
    """Yield ``(persona_id, task_record)`` pairs from every persona tasks.jsonl."""
    if not os.path.isdir(tasks_dir):
        return
    yielded = 0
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
                    record = json.loads(line)
                except json.JSONDecodeError:
                    continue
                yield persona_id, record
                yielded += 1
                if yielded >= max_tasks:
                    return


def _build_cfg(step_cfg: Dict[str, Any], api_configs: Dict[str, Any]) -> ModelConfig:
    return ModelConfig.from_step(step_cfg, api_configs)


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="apex/configs/apex_solve.yaml")
    args = parser.parse_args(argv)

    load_apex_env()

    with open(args.config, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    api_configs = config["api_configs"]
    agent_cfg = _build_cfg(config["step_models"]["SolveAgent"], api_configs)

    max_workers = int(config["processing"]["max_workers"])
    max_tasks = int(config["processing"]["max_tasks"])
    repeat_times = int(config["processing"].get("repeat_times", 1))
    max_steps = int(config["solve"].get("max_steps", 120))

    tasks_dir = config["paths"]["tasks_dir"]
    out_root = config["paths"]["output_root"]
    processed_path = config["paths"]["already_processed_path"]
    os.makedirs(out_root, exist_ok=True)

    already_done = _load_processed(processed_path)

    jobs: List[Tuple[str, Dict[str, Any], int]] = []
    for persona_id, record in _iter_tasks(tasks_dir, max_tasks):
        task_id = record.get("id") or record.get("task_id")
        if not task_id:
            continue
        for rep in range(repeat_times):
            if (persona_id, task_id, rep) in already_done:
                continue
            jobs.append((persona_id, record, rep))

    print(f"[apex/solve] {len(jobs)} solve job(s) to run "
          f"(already done: {len(already_done)})")

    def _run_one(persona_id: str, record: Dict[str, Any], repeat_idx: int) -> Dict[str, Any]:
        task_id = record.get("id") or record.get("task_id")
        out_dir = os.path.join(out_root, persona_id, task_id)
        if repeat_times > 1:
            out_dir = os.path.join(out_dir, f"rep_{repeat_idx}")
        try:
            result = solve_task(
                task_record=record,
                agent_cfg=agent_cfg,
                max_steps=max_steps,
            )
            solution = {
                "persona_id": persona_id,
                "task_id": task_id,
                "repeat_idx": repeat_idx,
                "agent_task": record.get("agent_task"),
                "gold_final_answer": record.get("gold_final_answer"),
                "rubric": record.get("rubric"),
                "final_answer": result.get("final_answer"),
                "step_count": result.get("step_count"),
                "terminated_reason": result.get("terminated_reason"),
                "trajectory": result.get("trajectory", []),
            }
            _write_json(os.path.join(out_dir, "solution.json"), solution)
            _write_json(os.path.join(out_dir, "final_world.json"), result.get("final_world", {}))
            _write_json(os.path.join(out_dir, "messages.json"), result.get("messages", []))
            info = {
                "ok": True,
                "step_count": result.get("step_count"),
                "terminated_reason": result.get("terminated_reason"),
            }
        except Exception as exc:
            os.makedirs(out_dir, exist_ok=True)
            _write_json(os.path.join(out_dir, "error.json"), {
                "error": str(exc),
                "traceback": traceback.format_exc(),
            })
            info = {"ok": False, "error": str(exc)}
        _mark_processed(processed_path, persona_id, task_id, repeat_idx, info)
        return {"persona_id": persona_id, "task_id": task_id,
                "repeat_idx": repeat_idx, **info}

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = [pool.submit(_run_one, p, r, i) for p, r, i in jobs]
        for fut in as_completed(futures):
            info = fut.result()
            print(f"[apex/solve] done {info.get('persona_id')}/{info.get('task_id')}"
                  f" rep={info.get('repeat_idx')} ok={info.get('ok')} "
                  f"steps={info.get('step_count')} term={info.get('terminated_reason')}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
