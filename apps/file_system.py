"""File system application simulator.

State shape::

    {
        "files": {
            "/path/to/file.ext": {
                "content": "...",
                "size": 123,
                "created_at": "2025-01-01T09:00:00",
                "modified_at": "2025-01-01T09:00:00",
                "mime": "text/plain",
            },
            ...
        }
    }

Directories are implicit: any prefix of an existing file path is treated as a
directory. ``list_dir`` returns immediate children grouped into files and dirs.
"""
from __future__ import annotations

import os
import copy
from datetime import datetime
from typing import Any, Dict, List, Tuple

from .base import make_schema, ok, err, require, AppState, ToolResult


APP_NAME = "file_system"


def initial_state() -> AppState:
    return {"files": {}}


# ---------------------------------------------------------------------------
# Schema declarations
# ---------------------------------------------------------------------------


def tool_schemas() -> List[Dict[str, Any]]:
    return [
        make_schema(
            name="fs_list_dir",
            description="List immediate files and subdirectories under a directory path.",
            parameters={
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Absolute directory path, e.g. '/projects'."},
                },
                "required": ["path"],
            },
            app=APP_NAME, operation="query", target_collection="files", mutates_state=False,
        ),
        make_schema(
            name="fs_read_file",
            description="Read the full text content of a file by absolute path.",
            parameters={
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Absolute file path."},
                },
                "required": ["path"],
            },
            app=APP_NAME, operation="query", target_collection="files", mutates_state=False,
        ),
        make_schema(
            name="fs_write_file",
            description="Create or overwrite a file with the given content.",
            parameters={
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "content": {"type": "string"},
                    "mime": {"type": "string", "description": "Optional MIME hint, defaults to 'text/plain'."},
                },
                "required": ["path", "content"],
            },
            app=APP_NAME, operation="create", target_collection="files", mutates_state=True,
        ),
        make_schema(
            name="fs_move_file",
            description="Move/rename a file from src to dst (overwrites if dst exists).",
            parameters={
                "type": "object",
                "properties": {
                    "src": {"type": "string"},
                    "dst": {"type": "string"},
                },
                "required": ["src", "dst"],
            },
            app=APP_NAME, operation="update", target_collection="files", mutates_state=True,
        ),
        make_schema(
            name="fs_delete_file",
            description="Delete a file by absolute path.",
            parameters={
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"],
            },
            app=APP_NAME, operation="delete", target_collection="files", mutates_state=True,
        ),
        make_schema(
            name="fs_search_files",
            description="Find files whose path or content contains the given query substring (case-insensitive).",
            parameters={
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "path_prefix": {"type": "string", "description": "Optional directory prefix to limit the search."},
                    "limit": {"type": "integer", "description": "Maximum matches to return (default 20)."},
                },
                "required": ["query"],
            },
            app=APP_NAME, operation="query", target_collection="files", mutates_state=False,
        ),
    ]


# ---------------------------------------------------------------------------
# Execution
# ---------------------------------------------------------------------------


def _now() -> str:
    return datetime.utcnow().replace(microsecond=0).isoformat()


def _normalize(path: str) -> str:
    if not path.startswith("/"):
        path = "/" + path
    # Collapse double slashes but keep root.
    while "//" in path:
        path = path.replace("//", "/")
    if len(path) > 1 and path.endswith("/"):
        path = path[:-1]
    return path


def execute(tool_name: str, args: Dict[str, Any], app_state: AppState) -> Tuple[ToolResult, AppState]:
    new_state = copy.deepcopy(app_state)
    files: Dict[str, Dict[str, Any]] = new_state.setdefault("files", {})

    if tool_name == "fs_list_dir":
        ok_args, missing = require(args, "path")
        if not ok_args:
            return missing, app_state
        prefix = _normalize(args["path"])
        prefix_with_sep = prefix if prefix.endswith("/") else prefix + "/"
        if prefix == "/":
            prefix_with_sep = "/"

        sub_files: List[str] = []
        sub_dirs: set = set()
        for p in files:
            if not p.startswith(prefix_with_sep):
                continue
            tail = p[len(prefix_with_sep):]
            if "/" in tail:
                sub_dirs.add(tail.split("/", 1)[0])
            else:
                sub_files.append(p)
        return ok({
            "path": prefix,
            "files": sorted(sub_files),
            "subdirectories": sorted(sub_dirs),
        }), app_state

    if tool_name == "fs_read_file":
        ok_args, missing = require(args, "path")
        if not ok_args:
            return missing, app_state
        path = _normalize(args["path"])
        rec = files.get(path)
        if rec is None:
            return err("not_found", f"File not found: {path}"), app_state
        return ok({
            "path": path,
            "content": rec["content"],
            "size": rec.get("size", len(rec.get("content", ""))),
            "modified_at": rec.get("modified_at"),
            "mime": rec.get("mime", "text/plain"),
        }), app_state

    if tool_name == "fs_write_file":
        ok_args, missing = require(args, "path", "content")
        if not ok_args:
            return missing, new_state
        path = _normalize(args["path"])
        content = args["content"]
        mime = args.get("mime", "text/plain")
        now = _now()
        existing = files.get(path)
        files[path] = {
            "content": content,
            "size": len(content),
            "created_at": existing["created_at"] if existing else now,
            "modified_at": now,
            "mime": mime,
        }
        return ok({"path": path, "created": existing is None, "size": len(content)}), new_state

    if tool_name == "fs_move_file":
        ok_args, missing = require(args, "src", "dst")
        if not ok_args:
            return missing, new_state
        src, dst = _normalize(args["src"]), _normalize(args["dst"])
        rec = files.get(src)
        if rec is None:
            return err("not_found", f"Source not found: {src}"), app_state
        files[dst] = rec
        files[dst]["modified_at"] = _now()
        if src != dst:
            del files[src]
        return ok({"src": src, "dst": dst}), new_state

    if tool_name == "fs_delete_file":
        ok_args, missing = require(args, "path")
        if not ok_args:
            return missing, new_state
        path = _normalize(args["path"])
        if path not in files:
            return err("not_found", f"File not found: {path}"), app_state
        del files[path]
        return ok({"path": path, "deleted": True}), new_state

    if tool_name == "fs_search_files":
        ok_args, missing = require(args, "query")
        if not ok_args:
            return missing, app_state
        query = str(args["query"]).lower()
        prefix = _normalize(args.get("path_prefix") or "/")
        limit = int(args.get("limit") or 20)
        matches: List[Dict[str, Any]] = []
        for p, rec in files.items():
            if prefix != "/" and not p.startswith(prefix.rstrip("/") + "/") and p != prefix:
                continue
            hay = (p + "\n" + rec.get("content", "")).lower()
            if query in hay:
                matches.append({
                    "path": p,
                    "size": rec.get("size"),
                    "snippet": _make_snippet(rec.get("content", ""), query),
                })
                if len(matches) >= limit:
                    break
        return ok({"query": args["query"], "matches": matches, "count": len(matches)}), app_state

    return err("unknown_tool", f"Unknown file_system tool: {tool_name}"), app_state


def _make_snippet(content: str, query: str, radius: int = 60) -> str:
    if not content:
        return ""
    lower = content.lower()
    idx = lower.find(query.lower())
    if idx < 0:
        return content[:120]
    start = max(0, idx - radius)
    end = min(len(content), idx + len(query) + radius)
    prefix = "..." if start > 0 else ""
    suffix = "..." if end < len(content) else ""
    return f"{prefix}{content[start:end]}{suffix}"
