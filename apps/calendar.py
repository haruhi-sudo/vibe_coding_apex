"""Calendar application simulator.

State shape::

    {
        "next_id": 5,
        "events": [
            {
                "id": "evt_000001",
                "title": "...",
                "description": "...",
                "start": "2025-01-01T09:00:00",
                "end":   "2025-01-01T10:00:00",
                "location": "...",
                "attendees": ["a@x.com", ...],
                "organizer": "self@company.com",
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


APP_NAME = "calendar"


def initial_state() -> AppState:
    return {"next_id": 1, "events": []}


def tool_schemas() -> List[Dict[str, Any]]:
    return [
        make_schema(
            name="cal_list_events",
            description="List events whose start time falls within [date_from, date_to] inclusive.",
            parameters={
                "type": "object",
                "properties": {
                    "date_from": {"type": "string", "description": "ISO date or datetime."},
                    "date_to": {"type": "string", "description": "ISO date or datetime."},
                    "limit": {"type": "integer"},
                },
                "required": ["date_from", "date_to"],
            },
            app=APP_NAME, operation="query", target_collection="events", mutates_state=False,
        ),
        make_schema(
            name="cal_get_event",
            description="Fetch full details of a single calendar event by id.",
            parameters={
                "type": "object",
                "properties": {"event_id": {"type": "string"}},
                "required": ["event_id"],
            },
            app=APP_NAME, operation="query", target_collection="events", mutates_state=False,
        ),
        make_schema(
            name="cal_create_event",
            description="Create a new calendar event.",
            parameters={
                "type": "object",
                "properties": {
                    "title": {"type": "string"},
                    "start": {"type": "string"},
                    "end": {"type": "string"},
                    "description": {"type": "string"},
                    "location": {"type": "string"},
                    "attendees": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["title", "start", "end"],
            },
            app=APP_NAME, operation="create", target_collection="events", mutates_state=True,
        ),
        make_schema(
            name="cal_update_event",
            description="Update fields of an existing event.",
            parameters={
                "type": "object",
                "properties": {
                    "event_id": {"type": "string"},
                    "fields": {
                        "type": "object",
                        "description": "Subset of {title,start,end,description,location,attendees}.",
                    },
                },
                "required": ["event_id", "fields"],
            },
            app=APP_NAME, operation="update", target_collection="events", mutates_state=True,
        ),
        make_schema(
            name="cal_delete_event",
            description="Delete a calendar event by id.",
            parameters={
                "type": "object",
                "properties": {"event_id": {"type": "string"}},
                "required": ["event_id"],
            },
            app=APP_NAME, operation="delete", target_collection="events", mutates_state=True,
        ),
    ]


_ALLOWED_UPDATE_FIELDS = {"title", "start", "end", "description", "location", "attendees"}


def _next_id(state: AppState) -> str:
    n = int(state.get("next_id", 1))
    state["next_id"] = n + 1
    return f"evt_{n:06d}"


def execute(tool_name: str, args: Dict[str, Any], app_state: AppState) -> Tuple[ToolResult, AppState]:
    new_state = copy.deepcopy(app_state)
    events: List[Dict[str, Any]] = new_state.setdefault("events", [])

    if tool_name == "cal_list_events":
        ok_args, missing = require(args, "date_from", "date_to")
        if not ok_args:
            return missing, app_state
        d_from, d_to = args["date_from"], args["date_to"]
        limit = int(args.get("limit") or 50)
        items = [e for e in events if e.get("start", "") >= d_from and e.get("start", "") <= d_to + "T23:59:59"]
        items = sorted(items, key=lambda e: e.get("start", ""))[:limit]
        return ok({"count": len(items), "events": items}), app_state

    if tool_name == "cal_get_event":
        ok_args, missing = require(args, "event_id")
        if not ok_args:
            return missing, app_state
        e = next((x for x in events if x.get("id") == args["event_id"]), None)
        if e is None:
            return err("not_found", f"Event not found: {args['event_id']}"), app_state
        return ok({"event": e}), app_state

    if tool_name == "cal_create_event":
        ok_args, missing = require(args, "title", "start", "end")
        if not ok_args:
            return missing, new_state
        eid = _next_id(new_state)
        evt = {
            "id": eid,
            "title": args["title"],
            "start": args["start"],
            "end": args["end"],
            "description": args.get("description", ""),
            "location": args.get("location", ""),
            "attendees": list(args.get("attendees") or []),
            "organizer": new_state.get("organizer", "self@company.com"),
        }
        new_state["events"].append(evt)
        return ok({"id": eid, "event": evt}), new_state

    if tool_name == "cal_update_event":
        ok_args, missing = require(args, "event_id", "fields")
        if not ok_args:
            return missing, new_state
        evt = next((x for x in new_state["events"] if x.get("id") == args["event_id"]), None)
        if evt is None:
            return err("not_found", f"Event not found: {args['event_id']}"), app_state
        fields = args["fields"] or {}
        updated = {}
        for k, v in fields.items():
            if k in _ALLOWED_UPDATE_FIELDS:
                evt[k] = v
                updated[k] = v
        return ok({"id": evt["id"], "updated": updated}), new_state

    if tool_name == "cal_delete_event":
        ok_args, missing = require(args, "event_id")
        if not ok_args:
            return missing, new_state
        before = len(new_state["events"])
        new_state["events"] = [x for x in new_state["events"] if x.get("id") != args["event_id"]]
        if len(new_state["events"]) == before:
            return err("not_found", f"Event not found: {args['event_id']}"), app_state
        return ok({"id": args["event_id"], "deleted": True}), new_state

    return err("unknown_tool", f"Unknown calendar tool: {tool_name}"), app_state
