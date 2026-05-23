"""Docs application simulator (structured rich-text documents).

State shape::

    {
        "next_id": 3,
        "documents": {
            "doc_000001": {
                "id": "doc_000001",
                "title": "...",
                "folder": "/projects/strategy",
                "sections": [
                    {"id": "sec_1", "heading": "Intro", "body": "..."},
                    ...
                ],
                "created_at": "...",
                "modified_at": "...",
            }
        }
    }
"""
from __future__ import annotations

import copy
from datetime import datetime
from typing import Any, Dict, List, Tuple

from .base import make_schema, ok, err, require, AppState, ToolResult


APP_NAME = "docs"


def initial_state() -> AppState:
    return {"next_id": 1, "documents": {}}


def tool_schemas() -> List[Dict[str, Any]]:
    return [
        make_schema(
            name="docs_list",
            description="List documents, optionally filtered by folder prefix.",
            parameters={
                "type": "object",
                "properties": {
                    "folder": {"type": "string", "description": "Optional folder prefix."},
                    "limit": {"type": "integer"},
                },
                "required": [],
            },
            app=APP_NAME, operation="query", target_collection="documents", mutates_state=False,
        ),
        make_schema(
            name="docs_read",
            description="Read a full document (all sections) by id.",
            parameters={
                "type": "object",
                "properties": {"doc_id": {"type": "string"}},
                "required": ["doc_id"],
            },
            app=APP_NAME, operation="query", target_collection="documents", mutates_state=False,
        ),
        make_schema(
            name="docs_create",
            description="Create a new structured document. ``sections`` is a list of {heading, body}.",
            parameters={
                "type": "object",
                "properties": {
                    "title": {"type": "string"},
                    "folder": {"type": "string"},
                    "sections": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "heading": {"type": "string"},
                                "body": {"type": "string"},
                            },
                            "required": ["heading", "body"],
                        },
                    },
                },
                "required": ["title", "sections"],
            },
            app=APP_NAME, operation="create", target_collection="documents", mutates_state=True,
        ),
        make_schema(
            name="docs_update_section",
            description="Replace the body of an existing section.",
            parameters={
                "type": "object",
                "properties": {
                    "doc_id": {"type": "string"},
                    "section_id": {"type": "string"},
                    "body": {"type": "string"},
                },
                "required": ["doc_id", "section_id", "body"],
            },
            app=APP_NAME, operation="update", target_collection="documents", mutates_state=True,
        ),
        make_schema(
            name="docs_append_section",
            description="Append a new section to a document.",
            parameters={
                "type": "object",
                "properties": {
                    "doc_id": {"type": "string"},
                    "heading": {"type": "string"},
                    "body": {"type": "string"},
                },
                "required": ["doc_id", "heading", "body"],
            },
            app=APP_NAME, operation="update", target_collection="documents", mutates_state=True,
        ),
    ]


def _now() -> str:
    return datetime.utcnow().replace(microsecond=0).isoformat()


def _next_id(state: AppState) -> str:
    n = int(state.get("next_id", 1))
    state["next_id"] = n + 1
    return f"doc_{n:06d}"


def execute(tool_name: str, args: Dict[str, Any], app_state: AppState) -> Tuple[ToolResult, AppState]:
    new_state = copy.deepcopy(app_state)
    docs: Dict[str, Dict[str, Any]] = new_state.setdefault("documents", {})

    if tool_name == "docs_list":
        folder = args.get("folder")
        limit = int(args.get("limit") or 50)
        items = []
        for d in docs.values():
            if folder and not (d.get("folder") or "").startswith(folder):
                continue
            items.append({
                "id": d["id"],
                "title": d.get("title"),
                "folder": d.get("folder"),
                "section_count": len(d.get("sections", [])),
                "modified_at": d.get("modified_at"),
            })
        items = sorted(items, key=lambda x: x.get("modified_at") or "", reverse=True)[:limit]
        return ok({"count": len(items), "documents": items}), app_state

    if tool_name == "docs_read":
        ok_args, missing = require(args, "doc_id")
        if not ok_args:
            return missing, app_state
        d = docs.get(args["doc_id"])
        if d is None:
            return err("not_found", f"Document not found: {args['doc_id']}"), app_state
        return ok({"document": d}), app_state

    if tool_name == "docs_create":
        ok_args, missing = require(args, "title", "sections")
        if not ok_args:
            return missing, new_state
        did = _next_id(new_state)
        secs_in = list(args["sections"]) or []
        sections = []
        for i, s in enumerate(secs_in, 1):
            sections.append({
                "id": f"sec_{i}",
                "heading": s.get("heading", ""),
                "body": s.get("body", ""),
            })
        now = _now()
        doc = {
            "id": did,
            "title": args["title"],
            "folder": args.get("folder", ""),
            "sections": sections,
            "created_at": now,
            "modified_at": now,
        }
        new_state["documents"][did] = doc
        return ok({"id": did, "section_count": len(sections)}), new_state

    if tool_name == "docs_update_section":
        ok_args, missing = require(args, "doc_id", "section_id", "body")
        if not ok_args:
            return missing, new_state
        d = new_state["documents"].get(args["doc_id"])
        if d is None:
            return err("not_found", f"Document not found: {args['doc_id']}"), app_state
        sec = next((s for s in d["sections"] if s["id"] == args["section_id"]), None)
        if sec is None:
            return err("not_found", f"Section not found: {args['section_id']}"), app_state
        sec["body"] = args["body"]
        d["modified_at"] = _now()
        return ok({"doc_id": d["id"], "section_id": sec["id"]}), new_state

    if tool_name == "docs_append_section":
        ok_args, missing = require(args, "doc_id", "heading", "body")
        if not ok_args:
            return missing, new_state
        d = new_state["documents"].get(args["doc_id"])
        if d is None:
            return err("not_found", f"Document not found: {args['doc_id']}"), app_state
        sid = f"sec_{len(d['sections']) + 1}"
        d["sections"].append({"id": sid, "heading": args["heading"], "body": args["body"]})
        d["modified_at"] = _now()
        return ok({"doc_id": d["id"], "section_id": sid}), new_state

    return err("unknown_tool", f"Unknown docs tool: {tool_name}"), app_state
