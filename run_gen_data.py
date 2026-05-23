"""APEX data-gen entry point.

Reads personas from a jsonl file and runs the world+task generation pipeline
for each persona in parallel.

Usage::

    python -m apex.run_gen_data --config apex/configs/apex_data_gen.yaml

Each persona's outputs land under ``<output_root>/<persona_id>/``. Already
processed personas are skipped via ``<output_root>/_processed.jsonl``.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Dict, List, Set

import yaml

# Allow running this file directly (``python apex/run_gen_data.py``).
_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from apex.functions.call_llms import ModelConfig
from apex.functions.env_loader import load_apex_env
from apex.graph.gen_world_pipeline import GenConfig, generate_for_persona


_LOG_LOCK = threading.Lock()


def _load_processed(path: str) -> Set[str]:
    if not os.path.exists(path):
        return set()
    done: Set[str] = set()
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            pid = row.get("persona_id")
            if pid:
                done.add(pid)
    return done


def _mark_processed(path: str, persona_id: str, summary: Dict[str, Any]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with _LOG_LOCK:
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps({"persona_id": persona_id, "summary": summary}, ensure_ascii=False) + "\n")


def _load_personas(path: str, max_n: int) -> List[Dict[str, Any]]:
    items: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                items.append(json.loads(line))
            except json.JSONDecodeError:
                continue
            if len(items) >= max_n:
                break
    return items


def _build_cfg(step_cfg: Dict[str, Any], api_configs: Dict[str, Any]) -> ModelConfig:
    return ModelConfig.from_step(step_cfg, api_configs)


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="apex/configs/apex_data_gen.yaml")
    args = parser.parse_args(argv)

    load_apex_env()

    with open(args.config, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    api_configs = config["api_configs"]
    bootstrap_cfg = _build_cfg(config["step_models"]["BootstrapAgent"], api_configs)
    workday_cfg = _build_cfg(config["step_models"]["WorkdayAgent"], api_configs)
    task_cfg = _build_cfg(config["step_models"]["TaskMinerAgent"], api_configs)

    gen_cfg = GenConfig(**(config.get("generation") or {}))
    max_workers = int(config["processing"]["max_workers"])
    max_personas = int(config["processing"]["max_personas"])

    persona_path = config["paths"]["persona_file"]
    out_root = config["paths"]["output_root"]
    processed_path = config["paths"]["already_processed_path"]
    os.makedirs(out_root, exist_ok=True)

    already_done = _load_processed(processed_path)
    personas = [p for p in _load_personas(persona_path, max_personas) if p.get("id") not in already_done]
    print(f"[apex/data-gen] {len(personas)} persona(s) to process (already done: {len(already_done)})")

    def _run_one(item: Dict[str, Any]) -> Dict[str, Any]:
        pid = item["id"]
        try:
            summary = generate_for_persona(
                persona_id=pid,
                persona=item["persona"],
                out_root=out_root,
                bootstrap_cfg=bootstrap_cfg,
                workday_cfg=workday_cfg,
                task_cfg=task_cfg,
                gen_cfg=gen_cfg,
            )
        except Exception as exc:
            summary = {"persona_id": pid, "ok": False, "error": str(exc)}
        _mark_processed(processed_path, pid, summary)
        return summary

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = [pool.submit(_run_one, p) for p in personas]
        for fut in as_completed(futures):
            summary = fut.result()
            print(f"[apex/data-gen] done {summary.get('persona_id')}: "
                  f"accepted={summary.get('tasks_accepted')} rejected={summary.get('tasks_rejected')}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
