"""Email application simulator.

State shape::

    {
        "next_id": 17,
        "user_email": "self@company.com",
        "messages": [
            {
                "id": "msg_000001",
                "folder": "inbox" | "sent" | "drafts" | "archive",
                "from": "alice@x.com",
                "to": ["self@company.com"],
                "cc": [],
                "subject": "...",
                "body": "...",
                "attachments": ["/projects/x.xlsx", ...],
                "timestamp": "2025-01-01T09:00:00",
                "thread_id": "thr_...",
                "read": false,
            },
            ...
        ]
    }
"""
from __future__ import annotations

import copy
from datetime import datetime
from typing import Any, Dict, List, Tuple

from .base import make_schema, ok, err, require, AppState, ToolResult


APP_NAME = "email"


def initial_state() -> AppState:
    return {
        "next_id": 1,
        "next_thread_id": 1,
        "user_email": "self@company.com",
        "messages": [],
    }


def tool_schemas() -> List[Dict[str, Any]]:
    return [
        make_schema(
            name="email_list",
            description="List email message headers in a folder (default 'inbox'), most recent first.",
            parameters={
                "type": "object",
                "properties": {
                    "folder": {"type": "string", "enum": ["inbox", "sent", "drafts", "archive"]},
                    "limit": {"type": "integer", "description": "Max headers to return (default 20)."},
                    "unread_only": {"type": "boolean"},
                },
                "required": [],
            },
            app=APP_NAME, operation="query", target_collection="messages", mutates_state=False,
        ),
        make_schema(
            name="email_read",
            description="Read the full body and metadata of a single email message by id.",
            parameters={
                "type": "object",
                "properties": {"email_id": {"type": "string"}},
                "required": ["email_id"],
            },
            app=APP_NAME, operation="query", target_collection="messages", mutates_state=True,
        ),
        make_schema(
            name="email_search",
            description="Search messages by free-text query in subject/body, optional sender or date range.",
            parameters={
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "sender": {"type": "string"},
                    "date_from": {"type": "string", "description": "ISO date inclusive."},
                    "date_to": {"type": "string", "description": "ISO date inclusive."},
                    "folder": {"type": "string", "enum": ["inbox", "sent", "drafts", "archive"]},
                    "limit": {"type": "integer"},
                },
                "required": ["query"],
            },
            app=APP_NAME, operation="query", target_collection="messages", mutates_state=False,
        ),
        make_schema(
            name="email_send",
            description="Send a new email. Stored under 'sent' folder.",
            parameters={
                "type": "object",
                "properties": {
                    "to": {"type": "array", "items": {"type": "string"}},
                    "cc": {"type": "array", "items": {"type": "string"}},
                    "subject": {"type": "string"},
                    "body": {"type": "string"},
                    "attachments": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["to", "subject", "body"],
            },
            app=APP_NAME, operation="create", target_collection="messages", mutates_state=True,
        ),
        make_schema(
            name="email_reply",
            description="Reply to an existing email; keeps the same thread.",
            parameters={
                "type": "object",
                "properties": {
                    "email_id": {"type": "string"},
                    "body": {"type": "string"},
                    "reply_all": {"type": "boolean"},
                },
                "required": ["email_id", "body"],
            },
            app=APP_NAME, operation="create", target_collection="messages", mutates_state=True,
        ),
    ]


def _now() -> str:
    return datetime.utcnow().replace(microsecond=0).isoformat()


def _next_id(state: AppState) -> str:
    n = int(state.get("next_id", 1))
    state["next_id"] = n + 1
    return f"msg_{n:06d}"


def _next_thread(state: AppState) -> str:
    n = int(state.get("next_thread_id", 1))
    state["next_thread_id"] = n + 1
    return f"thr_{n:06d}"


def _header(msg: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "id": msg["id"],
        "from": msg.get("from"),
        "to": msg.get("to", []),
        "subject": msg.get("subject", ""),
        "timestamp": msg.get("timestamp"),
        "folder": msg.get("folder"),
        "read": msg.get("read", False),
        "thread_id": msg.get("thread_id"),
        "has_attachments": bool(msg.get("attachments")),
    }


def execute(tool_name: str, args: Dict[str, Any], app_state: AppState) -> Tuple[ToolResult, AppState]:
    new_state = copy.deepcopy(app_state)
    messages: List[Dict[str, Any]] = new_state.setdefault("messages", [])
    user_email = new_state.get("user_email", "self@company.com")

    if tool_name == "email_list":
        folder = args.get("folder", "inbox")
        limit = int(args.get("limit") or 20)
        unread_only = bool(args.get("unread_only"))
        items = [m for m in messages if m.get("folder") == folder]
        if unread_only:
            items = [m for m in items if not m.get("read")]
        items = sorted(items, key=lambda m: m.get("timestamp", ""), reverse=True)[:limit]
        return ok({
            "folder": folder,
            "count": len(items),
            "headers": [_header(m) for m in items],
        }), app_state

    if tool_name == "email_read":
        ok_args, missing = require(args, "email_id")
        if not ok_args:
            return missing, app_state
        msg = next((m for m in messages if m.get("id") == args["email_id"]), None)
        if msg is None:
            return err("not_found", f"Email not found: {args['email_id']}"), app_state
        # Mark as read in the new state copy.
        msg_copy = next(m for m in new_state["messages"] if m.get("id") == args["email_id"])
        msg_copy["read"] = True
        return ok({
            "id": msg["id"],
            "from": msg.get("from"),
            "to": msg.get("to", []),
            "cc": msg.get("cc", []),
            "subject": msg.get("subject", ""),
            "body": msg.get("body", ""),
            "attachments": msg.get("attachments", []),
            "timestamp": msg.get("timestamp"),
            "thread_id": msg.get("thread_id"),
        }), new_state

    if tool_name == "email_search":
        ok_args, missing = require(args, "query")
        if not ok_args:
            return missing, app_state
        q = str(args["query"]).lower()
        folder = args.get("folder")
        sender = args.get("sender")
        date_from = args.get("date_from")
        date_to = args.get("date_to")
        limit = int(args.get("limit") or 20)
        matches = []
        for m in messages:
            if folder and m.get("folder") != folder:
                continue
            if sender and sender not in (m.get("from") or ""):
                continue
            ts = m.get("timestamp") or ""
            if date_from and ts < date_from:
                continue
            if date_to and ts[:10] > date_to:
                continue
            hay = (m.get("subject", "") + "\n" + m.get("body", "")).lower()
            if q in hay:
                matches.append(_header(m))
                if len(matches) >= limit:
                    break
        return ok({"query": args["query"], "count": len(matches), "headers": matches}), app_state

    if tool_name == "email_send":
        ok_args, missing = require(args, "to", "subject", "body")
        if not ok_args:
            return missing, new_state
        mid = _next_id(new_state)
        thread_id = _next_thread(new_state)
        new_msg = {
            "id": mid,
            "folder": "sent",
            "from": user_email,
            "to": list(args["to"]),
            "cc": list(args.get("cc") or []),
            "subject": args["subject"],
            "body": args["body"],
            "attachments": list(args.get("attachments") or []),
            "timestamp": _now(),
            "thread_id": thread_id,
            "read": True,
        }
        new_state["messages"].append(new_msg)
        return ok({"id": mid, "thread_id": thread_id, "folder": "sent"}), new_state

    if tool_name == "email_reply":
        ok_args, missing = require(args, "email_id", "body")
        if not ok_args:
            return missing, new_state
        original = next((m for m in new_state["messages"] if m.get("id") == args["email_id"]), None)
        if original is None:
            return err("not_found", f"Email not found: {args['email_id']}"), app_state
        recipients = [original.get("from")] if original.get("from") else []
        cc: List[str] = []
        if args.get("reply_all"):
            cc = [a for a in original.get("to", []) + original.get("cc", []) if a and a != user_email]
        mid = _next_id(new_state)
        reply = {
            "id": mid,
            "folder": "sent",
            "from": user_email,
            "to": [r for r in recipients if r],
            "cc": cc,
            "subject": ("Re: " + original.get("subject", "")).strip(),
            "body": args["body"],
            "attachments": [],
            "timestamp": _now(),
            "thread_id": original.get("thread_id") or _next_thread(new_state),
            "read": True,
            "in_reply_to": args["email_id"],
        }
        new_state["messages"].append(reply)
        return ok({"id": mid, "thread_id": reply["thread_id"], "in_reply_to": args["email_id"]}), new_state

    return err("unknown_tool", f"Unknown email tool: {tool_name}"), app_state
