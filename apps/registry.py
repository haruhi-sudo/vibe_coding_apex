"""Registry: aggregates all application simulators into a unified catalog.

Provides:
- ``APPS``: dict of ``app_name -> module`` so the dispatcher can route calls.
- ``initial_world()``: produces a fresh world with every app's empty state.
- ``all_tool_schemas()``: returns the flat list of every tool schema (used as
  the agent's tool catalog and as the LLM prompt for workday/task generation).
- ``tool_index()``: ``tool_name -> (app_name, schema_dict)`` lookup map.
"""
from __future__ import annotations

from typing import Any, Dict, List, Tuple

from . import file_system as _fs
from . import email as _email
from . import calendar as _cal
from . import docs as _docs
from . import sheets as _sheets


APPS = {
    _fs.APP_NAME: _fs,
    _email.APP_NAME: _email,
    _cal.APP_NAME: _cal,
    _docs.APP_NAME: _docs,
    _sheets.APP_NAME: _sheets,
}


def initial_world() -> Dict[str, Any]:
    """Return a fresh world dict with every app's empty initial state."""
    return {name: module.initial_state() for name, module in APPS.items()}


def all_tool_schemas() -> List[Dict[str, Any]]:
    schemas: List[Dict[str, Any]] = []
    for module in APPS.values():
        schemas.extend(module.tool_schemas())
    return schemas


def tool_index() -> Dict[str, Tuple[str, Dict[str, Any]]]:
    """Build a ``tool_name -> (app_name, schema)`` map."""
    index: Dict[str, Tuple[str, Dict[str, Any]]] = {}
    for app_name, module in APPS.items():
        for schema in module.tool_schemas():
            tool_name = schema["function"]["name"]
            if tool_name in index:
                raise ValueError(
                    f"Duplicate tool name across apps: {tool_name} in {index[tool_name][0]} and {app_name}"
                )
            index[tool_name] = (app_name, schema)
    return index


_INDEX_CACHE: Dict[str, Tuple[str, Dict[str, Any]]] = {}


def lookup(tool_name: str) -> Tuple[str, Dict[str, Any]]:
    """Return ``(app_name, schema)`` for ``tool_name``; raises KeyError if unknown."""
    global _INDEX_CACHE
    if not _INDEX_CACHE:
        _INDEX_CACHE = tool_index()
    if tool_name not in _INDEX_CACHE:
        raise KeyError(tool_name)
    return _INDEX_CACHE[tool_name]
