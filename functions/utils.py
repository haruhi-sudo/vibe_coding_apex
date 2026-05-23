"""Shared utilities: JSON extraction and world-diff helpers."""
from __future__ import annotations

import copy
import json
import re
from typing import Any, Dict, List, Optional


_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)


def extract_json(text: str) -> Optional[Any]:
    """Robustly extract a JSON object/array from a (possibly fenced) LLM reply.

    Tries, in order:
    1. A fenced ``json ... `` block.
    2. The first balanced ``{...}`` or ``[...]`` substring.
    3. The raw text as JSON.
    Returns ``None`` if nothing parses.
    """
    if not text:
        return None
    candidates: List[str] = []
    for m in _FENCE_RE.finditer(text):
        candidates.append(m.group(1).strip())

    # Find every balanced JSON object/array substring.
    candidates.extend(_balanced_blocks(text))
    candidates.append(text.strip())

    for raw in candidates:
        raw = raw.strip()
        if not raw:
            continue
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            continue
    return None


def _balanced_blocks(text: str) -> List[str]:
    """Return all top-level balanced ``{...}`` and ``[...]`` substrings."""
    out: List[str] = []
    for open_ch, close_ch in (("{", "}"), ("[", "]")):
        depth = 0
        start = -1
        in_str = False
        esc = False
        for i, ch in enumerate(text):
            if in_str:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    in_str = False
                continue
            if ch == '"':
                in_str = True
                continue
            if ch == open_ch:
                if depth == 0:
                    start = i
                depth += 1
            elif ch == close_ch and depth > 0:
                depth -= 1
                if depth == 0 and start >= 0:
                    out.append(text[start : i + 1])
                    start = -1
    return out


# ---------------------------------------------------------------------------
# World diff
# ---------------------------------------------------------------------------


def world_diff(before: Dict[str, Any], after: Dict[str, Any]) -> Dict[str, Any]:
    """Compute a coarse per-app diff between two world snapshots.

    Returns a dict keyed by app name with new/modified/deleted record ids when
    we can identify a primary key, otherwise a generic ``changed: True`` flag.
    """
    diff: Dict[str, Any] = {}
    apps = set(before) | set(after)
    for app in apps:
        b = before.get(app) or {}
        a = after.get(app) or {}
        app_diff = _diff_for_app(app, b, a)
        if app_diff:
            diff[app] = app_diff
    return diff


def _diff_for_app(app: str, before: Dict[str, Any], after: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    if app == "file_system":
        b_files = (before.get("files") or {})
        a_files = (after.get("files") or {})
        added = sorted(set(a_files) - set(b_files))
        removed = sorted(set(b_files) - set(a_files))
        modified = sorted(
            p for p in set(a_files) & set(b_files)
            if (b_files[p].get("content") != a_files[p].get("content"))
        )
        if not (added or removed or modified):
            return None
        return {"added": added, "removed": removed, "modified": modified}

    if app == "email":
        b_ids = {m["id"]: m for m in (before.get("messages") or [])}
        a_ids = {m["id"]: m for m in (after.get("messages") or [])}
        added = sorted(set(a_ids) - set(b_ids))
        removed = sorted(set(b_ids) - set(a_ids))
        if not (added or removed):
            return None
        return {"added": added, "removed": removed}

    if app == "calendar":
        b_ids = {e["id"]: e for e in (before.get("events") or [])}
        a_ids = {e["id"]: e for e in (after.get("events") or [])}
        added = sorted(set(a_ids) - set(b_ids))
        removed = sorted(set(b_ids) - set(a_ids))
        modified = sorted(
            eid for eid in set(b_ids) & set(a_ids) if b_ids[eid] != a_ids[eid]
        )
        if not (added or removed or modified):
            return None
        return {"added": added, "removed": removed, "modified": modified}

    if app == "docs":
        b_docs = before.get("documents") or {}
        a_docs = after.get("documents") or {}
        added = sorted(set(a_docs) - set(b_docs))
        removed = sorted(set(b_docs) - set(a_docs))
        modified = sorted(
            did for did in set(b_docs) & set(a_docs) if b_docs[did] != a_docs[did]
        )
        if not (added or removed or modified):
            return None
        return {"added": added, "removed": removed, "modified": modified}

    if app == "sheets":
        b_sh = before.get("sheets") or {}
        a_sh = after.get("sheets") or {}
        added = sorted(set(a_sh) - set(b_sh))
        removed = sorted(set(b_sh) - set(a_sh))
        modified = sorted(
            sid for sid in set(b_sh) & set(a_sh) if b_sh[sid] != a_sh[sid]
        )
        if not (added or removed or modified):
            return None
        return {"added": added, "removed": removed, "modified": modified}

    return {"changed": before != after}


# ---------------------------------------------------------------------------
# World summary (compact view of every app for prompts)
# ---------------------------------------------------------------------------


def world_summary(world: Dict[str, Any], *, max_items: int = 12) -> Dict[str, Any]:
    """Compact, prompt-friendly summary of a world, listing record headers only."""
    summary: Dict[str, Any] = {}

    fs = (world.get("file_system") or {}).get("files") or {}
    summary["file_system"] = {
        "file_count": len(fs),
        "sample_paths": sorted(fs)[:max_items],
    }

    emails = (world.get("email") or {}).get("messages") or []
    summary["email"] = {
        "message_count": len(emails),
        "samples": [
            {"id": m["id"], "folder": m.get("folder"), "from": m.get("from"),
             "subject": m.get("subject"), "timestamp": m.get("timestamp")}
            for m in sorted(emails, key=lambda m: m.get("timestamp", ""), reverse=True)[:max_items]
        ],
    }

    events = (world.get("calendar") or {}).get("events") or []
    summary["calendar"] = {
        "event_count": len(events),
        "samples": [
            {"id": e["id"], "title": e.get("title"), "start": e.get("start")}
            for e in sorted(events, key=lambda e: e.get("start", ""))[:max_items]
        ],
    }

    docs = (world.get("docs") or {}).get("documents") or {}
    summary["docs"] = {
        "doc_count": len(docs),
        "samples": [
            {"id": d["id"], "title": d.get("title"), "folder": d.get("folder"),
             "section_count": len(d.get("sections", []))}
            for d in list(docs.values())[:max_items]
        ],
    }

    sheets = (world.get("sheets") or {}).get("sheets") or {}
    summary["sheets"] = {
        "sheet_count": len(sheets),
        "samples": [
            {"id": s["id"], "title": s.get("title"), "folder": s.get("folder"),
             "cell_count": len(s.get("cells", {}))}
            for s in list(sheets.values())[:max_items]
        ],
    }
    return summary
