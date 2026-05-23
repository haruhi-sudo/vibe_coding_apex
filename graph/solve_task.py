"""APEX agent solver.

A minimal LangGraph with two nodes:
    reason_and_act <--> mock_tools
There is NO mock_user, NO branching: the agent receives the task once and
runs until it emits ``<answer>...</answer>`` or hits the step budget.

The agent prompt:
- system: persona context, compact world snapshot, full tool catalog,
  output protocol (``<tool_call>`` / ``<answer>`` tags).
- user: the task instruction itself.

State carried through the graph:
- ``world``: current dispatcher-managed world
- ``messages``: full chat history
- ``trajectory``: per-step records ``{thought, tool_calls, tool_results}``
- ``final_answer``: set when the agent emits an answer tag
- ``step_count``
"""
from __future__ import annotations

import copy
import json
from typing import Any, Dict, List, Optional, TypedDict

from langgraph.graph import StateGraph, END
from langchain_core.runnables import RunnableConfig

from apex.apps import registry
from apex.functions.call_llms import ModelConfig, call_llm_messages
from apex.functions.deterministic_dispatcher import (
    dispatch,
    parse_final_answer,
    parse_tool_calls,
)
from apex.functions.utils import world_summary
from apex.functions.world_bootstrap import _format_tool_catalog


class AgentState(TypedDict, total=False):
    world: Dict[str, Any]
    messages: List[Dict[str, str]]
    trajectory: List[Dict[str, Any]]
    step_count: int
    final_answer: Optional[str]
    finished: bool
    pending_tool_calls: List[Dict[str, Any]]
    last_assistant: str
    # Static, set once:
    persona_context: Dict[str, Any]
    agent_task: str
    max_steps: int


SYSTEM_PROMPT_TEMPLATE = """You are a professional digital worker. You are operating inside the workspace of the persona described below. You have access to five applications and their tools (file system, email, calendar, docs, sheets).

## Persona context
{persona_context}

## Workspace snapshot (compact, may be incomplete; use tools to inspect details)
{world_snapshot}

## Output protocol
- Each turn you may emit ONE OR MORE `<tool_call>` blocks. Each block must be a JSON object with `name` and `arguments`:
  <tool_call>{{"name": "<tool>", "arguments": {{...}}}}</tool_call>
- Always prefix your tool call(s) with a brief reasoning sentence.
- When you have enough information to answer the user request, emit:
  <answer>...your final answer here...</answer>
- Do NOT ask the user questions; the user is not available. Make reasonable assumptions if anything is ambiguous.
- Do NOT call tools that are not listed below.

## Available tools
{tool_catalog}
"""


# ---------------------------------------------------------------------------
# Nodes
# ---------------------------------------------------------------------------


def _reason_and_act(state: AgentState, config: RunnableConfig) -> AgentState:
    if state.get("finished"):
        return {}
    if state.get("step_count", 0) >= state.get("max_steps", 120):
        return {"finished": True, "final_answer": state.get("final_answer")}

    cfg: ModelConfig = config["configurable"]["agent_model_config"]
    messages = list(state["messages"])
    new_messages = call_llm_messages(messages, cfg)
    assistant = new_messages[-1]["content"] or ""

    final_answer = parse_final_answer(assistant)
    tool_calls = parse_tool_calls(assistant)

    update: Dict[str, Any] = {
        "messages": new_messages,
        "step_count": state.get("step_count", 0) + 1,
        "last_assistant": assistant,
    }

    if final_answer is not None:
        update["final_answer"] = final_answer
        update["finished"] = True
        return update

    if not tool_calls:
        # No tool call and no answer -> ask the agent to try again.
        nudge = {
            "role": "user",
            "content": (
                "You did not emit any <tool_call> or <answer>. Please continue: "
                "either call a tool with <tool_call>...</tool_call> or emit "
                "<answer>...</answer> if you are done."
            ),
        }
        update["messages"] = [*new_messages, nudge]
        update["pending_tool_calls"] = []
        return update

    update["pending_tool_calls"] = tool_calls
    return update


def _mock_tools(state: AgentState, config: RunnableConfig) -> AgentState:
    world = state.get("world") or {}
    pending = state.get("pending_tool_calls") or []
    messages = list(state["messages"])
    trajectory = list(state.get("trajectory") or [])

    response_chunks: List[str] = []
    step_record: Dict[str, Any] = {
        "step": state.get("step_count"),
        "thought": state.get("last_assistant", ""),
        "tool_calls": [],
        "tool_results": [],
    }
    for call in pending:
        name = call.get("name")
        args = call.get("arguments") or {}
        result, world = dispatch(name, args, world)
        response_chunks.append(
            f"<tool_response>{json.dumps({'tool': name, 'result': result}, ensure_ascii=False)}</tool_response>"
        )
        step_record["tool_calls"].append({"name": name, "arguments": args})
        step_record["tool_results"].append(result)

    messages.append({"role": "user", "content": "\n".join(response_chunks)})
    trajectory.append(step_record)
    return {
        "world": world,
        "messages": messages,
        "trajectory": trajectory,
        "pending_tool_calls": [],
    }


def _router(state: AgentState) -> str:
    if state.get("finished"):
        return "end"
    if state.get("pending_tool_calls"):
        return "tool"
    return "agent"


# ---------------------------------------------------------------------------
# Graph build
# ---------------------------------------------------------------------------


def build_graph():
    builder = StateGraph(AgentState, config_schema=RunnableConfig)
    builder.add_node("reason_and_act", _reason_and_act)
    builder.add_node("mock_tools", _mock_tools)
    builder.set_entry_point("reason_and_act")
    builder.add_conditional_edges(
        "reason_and_act",
        _router,
        {"tool": "mock_tools", "agent": "reason_and_act", "end": END},
    )
    builder.add_edge("mock_tools", "reason_and_act")
    return builder.compile()


GRAPH = build_graph()


# ---------------------------------------------------------------------------
# High-level entrypoint
# ---------------------------------------------------------------------------


def solve_task(
    *,
    task_record: Dict[str, Any],
    agent_cfg: ModelConfig,
    max_steps: int = 120,
) -> Dict[str, Any]:
    """Run one full agent solve over ``task_record``.

    ``task_record`` is one line from the data-gen ``tasks.jsonl`` (so it
    contains ``persona_context``, ``world``, ``agent_task``, etc.).

    Returns a dict containing the final state plus extracted fields.
    """
    persona_context = task_record.get("persona_context") or {}
    world = copy.deepcopy(task_record.get("world") or registry.initial_world())
    agent_task = task_record["agent_task"]

    system_prompt = SYSTEM_PROMPT_TEMPLATE.format(
        persona_context=json.dumps(persona_context, ensure_ascii=False, indent=2),
        world_snapshot=json.dumps(world_summary(world), ensure_ascii=False, indent=2),
        tool_catalog=_format_tool_catalog(),
    )
    initial_state: AgentState = {
        "world": world,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": agent_task},
        ],
        "trajectory": [],
        "step_count": 0,
        "finished": False,
        "persona_context": persona_context,
        "agent_task": agent_task,
        "max_steps": max_steps,
    }
    config = {
        "configurable": {"agent_model_config": agent_cfg},
        "recursion_limit": max_steps * 3,
    }
    final_state = GRAPH.invoke(initial_state, config=config)

    return {
        "final_answer": final_state.get("final_answer"),
        "trajectory": final_state.get("trajectory", []),
        "messages": final_state.get("messages", []),
        "final_world": final_state.get("world", {}),
        "step_count": final_state.get("step_count", 0),
        "terminated_reason": (
            "answer" if final_state.get("final_answer") is not None
            else "max_steps" if final_state.get("step_count", 0) >= max_steps
            else "unknown"
        ),
    }
