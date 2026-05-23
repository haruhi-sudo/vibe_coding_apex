"""Common abstractions for application simulators in the APEX-style world.

Each application (file_system, email, calendar, docs, sheets) implements the
:class:`AppSimulator` protocol so they can be uniformly orchestrated by the
deterministic dispatcher.

Design notes
------------
- Each app owns a slice of the world state. The world is a plain ``dict`` of
  ``{app_name: app_state}`` so it is trivially JSON-serialisable and deep-
  copyable.
- Tools are described with OpenAI-style function schemas plus a small block of
  CRUD metadata (``operation``, ``target_collection``, ``mutates_state``) that
  is consumed by the data-generation pipeline (workday simulator, mutation
  diff tracking).
- ``execute`` MUST be pure: it takes the current app state and returns a new
  app state (the dispatcher takes care of deep-copying before calling).
- Errors are returned as structured dicts (``{"error": "...", "code": ...}``)
  instead of raising — this lets LLM agents see and recover from failures.
"""
from __future__ import annotations

from typing import Any, Dict, List, Protocol, Tuple


ToolResult = Dict[str, Any]
AppState = Dict[str, Any]


class AppSimulator(Protocol):
    """Minimum interface every application simulator must implement."""

    app_name: str

    def initial_state(self) -> AppState:  # pragma: no cover - protocol
        ...

    def tool_schemas(self) -> List[Dict[str, Any]]:  # pragma: no cover
        ...

    def execute(
        self,
        tool_name: str,
        args: Dict[str, Any],
        app_state: AppState,
    ) -> Tuple[ToolResult, AppState]:  # pragma: no cover - protocol
        ...


# ---------------------------------------------------------------------------
# Helpers shared across simulators.
# ---------------------------------------------------------------------------


def make_schema(
    *,
    name: str,
    description: str,
    parameters: Dict[str, Any],
    app: str,
    operation: str,
    target_collection: str,
    mutates_state: bool,
) -> Dict[str, Any]:
    """Build a uniform tool schema dict.

    The returned dict keeps OpenAI ``function`` shape on top, with APEX-specific
    metadata under top-level keys (``app``, ``operation``, ``target_collection``,
    ``mutates_state``) so the dispatcher can route and the workday simulator can
    track mutations.
    """
    assert operation in {"query", "create", "update", "delete"}, operation
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": parameters,
        },
        # APEX metadata (kept at the top-level dict, not inside ``function``)
        "app": app,
        "operation": operation,
        "target_collection": target_collection,
        "mutates_state": bool(mutates_state),
    }


def ok(result: Dict[str, Any]) -> ToolResult:
    """Wrap a successful tool result in a uniform envelope."""
    out = {"ok": True}
    out.update(result)
    return out


def err(code: str, message: str, **extra: Any) -> ToolResult:
    """Wrap an error result in a uniform envelope."""
    payload = {"ok": False, "error_code": code, "error": message}
    payload.update(extra)
    return payload


def require(args: Dict[str, Any], *names: str) -> Tuple[bool, ToolResult]:
    """Validate that the supplied args contain every required field."""
    missing = [n for n in names if n not in args or args[n] is None]
    if missing:
        return False, err(
            "missing_args",
            f"Missing required arguments: {', '.join(missing)}",
            missing=missing,
        )
    return True, {}
