"""Sheets application simulator.

A *sheet* is identified by ``sheet_id`` and holds a 2D grid of cells. Cells
are stored sparsely in a dict keyed by ``"A1"``-style references. Values may
be numbers, strings, or booleans.

Supported formulas (``compute_formula``):
    SUM(range), AVG(range), MIN(range), MAX(range), COUNT(range)
    SUMPRODUCT(range1, range2)
    PE(price, eps)               -- price-to-earnings ratio helper
    DIV(a, b), MUL(a, b), ADD(a, b), SUB(a, b)
    ROUND(value, digits)

State shape::

    {
        "next_id": 4,
        "sheets": {
            "sht_000001": {
                "id": "sht_000001",
                "title": "...",
                "folder": "/projects/x",
                "cells": {"A1": "Header", "B1": 12.5, ...},
                "created_at": "...",
                "modified_at": "...",
            }
        }
    }
"""
from __future__ import annotations

import copy
import re
from datetime import datetime
from typing import Any, Dict, List, Tuple

from .base import make_schema, ok, err, require, AppState, ToolResult


APP_NAME = "sheets"


def initial_state() -> AppState:
    return {"next_id": 1, "sheets": {}}


def tool_schemas() -> List[Dict[str, Any]]:
    return [
        make_schema(
            name="sheets_list",
            description="List spreadsheets, optionally filtered by folder prefix.",
            parameters={
                "type": "object",
                "properties": {"folder": {"type": "string"}, "limit": {"type": "integer"}},
                "required": [],
            },
            app=APP_NAME, operation="query", target_collection="sheets", mutates_state=False,
        ),
        make_schema(
            name="sheets_create",
            description="Create a new spreadsheet with optional initial cells (dict of A1->value).",
            parameters={
                "type": "object",
                "properties": {
                    "title": {"type": "string"},
                    "folder": {"type": "string"},
                    "cells": {"type": "object", "description": "Map from A1 reference to value."},
                },
                "required": ["title"],
            },
            app=APP_NAME, operation="create", target_collection="sheets", mutates_state=True,
        ),
        make_schema(
            name="sheets_read_range",
            description="Read a rectangular range (e.g. 'A1:C10') from a sheet. Returns 2D array of values.",
            parameters={
                "type": "object",
                "properties": {
                    "sheet_id": {"type": "string"},
                    "range": {"type": "string", "description": "A1-style range, e.g. 'A1:C10'."},
                },
                "required": ["sheet_id", "range"],
            },
            app=APP_NAME, operation="query", target_collection="sheets", mutates_state=False,
        ),
        make_schema(
            name="sheets_write_range",
            description="Write a 2D values array into a rectangular range.",
            parameters={
                "type": "object",
                "properties": {
                    "sheet_id": {"type": "string"},
                    "range": {"type": "string"},
                    "values": {
                        "type": "array",
                        "items": {"type": "array"},
                        "description": "2D array; outer = rows, inner = columns.",
                    },
                },
                "required": ["sheet_id", "range", "values"],
            },
            app=APP_NAME, operation="update", target_collection="sheets", mutates_state=True,
        ),
        make_schema(
            name="sheets_append_row",
            description="Append a single row to the bottom of an existing sheet.",
            parameters={
                "type": "object",
                "properties": {
                    "sheet_id": {"type": "string"},
                    "row": {"type": "array"},
                },
                "required": ["sheet_id", "row"],
            },
            app=APP_NAME, operation="update", target_collection="sheets", mutates_state=True,
        ),
        make_schema(
            name="sheets_compute_formula",
            description=(
                "Evaluate a restricted formula referencing cells or ranges of a sheet. "
                "Supported: SUM/AVG/MIN/MAX/COUNT(range), SUMPRODUCT(r1,r2), "
                "PE(price,eps), DIV/MUL/ADD/SUB(a,b), ROUND(v,digits). "
                "Arguments can be A1 references, A1:B5 ranges, or literal numbers."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "sheet_id": {"type": "string"},
                    "formula": {"type": "string"},
                },
                "required": ["sheet_id", "formula"],
            },
            app=APP_NAME, operation="query", target_collection="sheets", mutates_state=False,
        ),
    ]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


_A1_RE = re.compile(r"^([A-Z]+)(\d+)$")
_RANGE_RE = re.compile(r"^([A-Z]+\d+):([A-Z]+\d+)$")


def _col_to_idx(col: str) -> int:
    n = 0
    for ch in col:
        n = n * 26 + (ord(ch) - ord("A") + 1)
    return n  # 1-based


def _idx_to_col(idx: int) -> str:
    s = ""
    while idx > 0:
        idx, rem = divmod(idx - 1, 26)
        s = chr(ord("A") + rem) + s
    return s


def _parse_a1(ref: str):
    m = _A1_RE.match(ref.upper())
    if not m:
        return None
    return _col_to_idx(m.group(1)), int(m.group(2))


def _parse_range(rng: str):
    m = _RANGE_RE.match(rng.upper())
    if not m:
        return None
    a, b = _parse_a1(m.group(1)), _parse_a1(m.group(2))
    if not a or not b:
        return None
    c1, r1 = a
    c2, r2 = b
    return min(c1, c2), min(r1, r2), max(c1, c2), max(r1, r2)


def _range_refs(rng: str) -> List[str]:
    bounds = _parse_range(rng)
    if not bounds:
        return []
    c1, r1, c2, r2 = bounds
    refs = []
    for r in range(r1, r2 + 1):
        for c in range(c1, c2 + 1):
            refs.append(f"{_idx_to_col(c)}{r}")
    return refs


def _coerce_number(v) -> float:
    if isinstance(v, bool):
        return float(int(v))
    if isinstance(v, (int, float)):
        return float(v)
    if isinstance(v, str):
        try:
            return float(v)
        except ValueError:
            return float("nan")
    return float("nan")


def _now() -> str:
    return datetime.utcnow().replace(microsecond=0).isoformat()


def _next_id(state: AppState) -> str:
    n = int(state.get("next_id", 1))
    state["next_id"] = n + 1
    return f"sht_{n:06d}"


# ---------------------------------------------------------------------------
# Formula evaluation
# ---------------------------------------------------------------------------


_FORMULA_RE = re.compile(r"^([A-Z_]+)\s*\((.*)\)\s*$", re.DOTALL)


def _split_args(arg_str: str) -> List[str]:
    """Split top-level comma-separated args (no nested parentheses needed for our DSL)."""
    parts, depth, buf = [], 0, []
    for ch in arg_str:
        if ch == "(":
            depth += 1
            buf.append(ch)
        elif ch == ")":
            depth -= 1
            buf.append(ch)
        elif ch == "," and depth == 0:
            parts.append("".join(buf).strip())
            buf = []
        else:
            buf.append(ch)
    if buf:
        parts.append("".join(buf).strip())
    return parts


def _resolve_values(arg: str, cells: Dict[str, Any]) -> Tuple[List[float], List[Any]]:
    """Return (numeric_values, raw_values) for a formula argument."""
    arg = arg.strip()
    if ":" in arg and _parse_range(arg):
        raws = [cells.get(r) for r in _range_refs(arg)]
        nums = [_coerce_number(v) for v in raws if v is not None]
        return [n for n in nums if not _is_nan(n)], raws
    if _parse_a1(arg):
        raw = cells.get(arg.upper())
        n = _coerce_number(raw)
        return ([n] if not _is_nan(n) else []), [raw]
    # Literal number?
    try:
        n = float(arg)
        return [n], [n]
    except ValueError:
        return [], [arg]


def _is_nan(x: float) -> bool:
    return x != x


def _eval_formula(formula: str, cells: Dict[str, Any]) -> Tuple[Any, str]:
    f = formula.strip()
    if f.startswith("="):
        f = f[1:]
    m = _FORMULA_RE.match(f)
    if not m:
        return None, f"Cannot parse formula: {formula!r}"
    op = m.group(1).upper()
    args = _split_args(m.group(2))

    if op in {"SUM", "AVG", "AVERAGE", "MIN", "MAX", "COUNT"}:
        if not args:
            return None, f"{op} requires 1 argument"
        nums, raws = _resolve_values(args[0], cells)
        if op == "COUNT":
            return sum(1 for v in raws if v is not None and (isinstance(v, (int, float)) or (isinstance(v, str) and v.strip() != ""))), ""
        if not nums:
            return None, f"{op}: no numeric values"
        if op == "SUM":
            return sum(nums), ""
        if op in {"AVG", "AVERAGE"}:
            return sum(nums) / len(nums), ""
        if op == "MIN":
            return min(nums), ""
        if op == "MAX":
            return max(nums), ""

    if op == "SUMPRODUCT":
        if len(args) != 2:
            return None, "SUMPRODUCT requires exactly 2 range arguments"
        refs1, refs2 = _range_refs(args[0]), _range_refs(args[1])
        if len(refs1) != len(refs2) or not refs1:
            return None, "SUMPRODUCT ranges must be same non-zero length"
        total = 0.0
        for a, b in zip(refs1, refs2):
            va, vb = _coerce_number(cells.get(a)), _coerce_number(cells.get(b))
            if _is_nan(va) or _is_nan(vb):
                continue
            total += va * vb
        return total, ""

    if op == "PE":
        if len(args) != 2:
            return None, "PE requires (price, eps)"
        nums_p, _ = _resolve_values(args[0], cells)
        nums_e, _ = _resolve_values(args[1], cells)
        if not nums_p or not nums_e:
            return None, "PE: missing numeric values"
        eps = nums_e[0]
        if eps == 0:
            return None, "PE: eps is zero"
        return nums_p[0] / eps, ""

    binary = {"DIV": lambda a, b: a / b if b else None,
              "MUL": lambda a, b: a * b,
              "ADD": lambda a, b: a + b,
              "SUB": lambda a, b: a - b}
    if op in binary:
        if len(args) != 2:
            return None, f"{op} requires 2 arguments"
        na, _ = _resolve_values(args[0], cells)
        nb, _ = _resolve_values(args[1], cells)
        if not na or not nb:
            return None, f"{op}: missing numeric values"
        val = binary[op](na[0], nb[0])
        if val is None:
            return None, f"{op}: division by zero"
        return val, ""

    if op == "ROUND":
        if len(args) != 2:
            return None, "ROUND requires (value, digits)"
        nv, _ = _resolve_values(args[0], cells)
        nd, _ = _resolve_values(args[1], cells)
        if not nv or not nd:
            return None, "ROUND: missing numeric values"
        return round(nv[0], int(nd[0])), ""

    return None, f"Unsupported formula op: {op}"


# ---------------------------------------------------------------------------
# Tool execution
# ---------------------------------------------------------------------------


def execute(tool_name: str, args: Dict[str, Any], app_state: AppState) -> Tuple[ToolResult, AppState]:
    new_state = copy.deepcopy(app_state)
    sheets: Dict[str, Dict[str, Any]] = new_state.setdefault("sheets", {})

    if tool_name == "sheets_list":
        folder = args.get("folder")
        limit = int(args.get("limit") or 50)
        items = []
        for s in sheets.values():
            if folder and not (s.get("folder") or "").startswith(folder):
                continue
            items.append({
                "id": s["id"],
                "title": s.get("title"),
                "folder": s.get("folder"),
                "cell_count": len(s.get("cells", {})),
                "modified_at": s.get("modified_at"),
            })
        items = sorted(items, key=lambda x: x.get("modified_at") or "", reverse=True)[:limit]
        return ok({"count": len(items), "sheets": items}), app_state

    if tool_name == "sheets_create":
        ok_args, missing = require(args, "title")
        if not ok_args:
            return missing, new_state
        sid = _next_id(new_state)
        now = _now()
        cells = {k.upper(): v for k, v in (args.get("cells") or {}).items() if _parse_a1(k)}
        sheet = {
            "id": sid,
            "title": args["title"],
            "folder": args.get("folder", ""),
            "cells": cells,
            "created_at": now,
            "modified_at": now,
        }
        new_state["sheets"][sid] = sheet
        return ok({"id": sid, "cell_count": len(cells)}), new_state

    if tool_name == "sheets_read_range":
        ok_args, missing = require(args, "sheet_id", "range")
        if not ok_args:
            return missing, app_state
        s = sheets.get(args["sheet_id"])
        if s is None:
            return err("not_found", f"Sheet not found: {args['sheet_id']}"), app_state
        bounds = _parse_range(args["range"]) or (
            (lambda b: (b[0], b[1], b[0], b[1]) if b else None)(_parse_a1(args["range"]))
        )
        if not bounds:
            return err("bad_range", f"Invalid range: {args['range']}"), app_state
        c1, r1, c2, r2 = bounds
        grid = []
        for r in range(r1, r2 + 1):
            row = [s["cells"].get(f"{_idx_to_col(c)}{r}") for c in range(c1, c2 + 1)]
            grid.append(row)
        return ok({"sheet_id": s["id"], "range": args["range"], "values": grid}), app_state

    if tool_name == "sheets_write_range":
        ok_args, missing = require(args, "sheet_id", "range", "values")
        if not ok_args:
            return missing, new_state
        s = new_state["sheets"].get(args["sheet_id"])
        if s is None:
            return err("not_found", f"Sheet not found: {args['sheet_id']}"), app_state
        bounds = _parse_range(args["range"]) or (
            (lambda b: (b[0], b[1], b[0], b[1]) if b else None)(_parse_a1(args["range"]))
        )
        if not bounds:
            return err("bad_range", f"Invalid range: {args['range']}"), app_state
        c1, r1, c2, r2 = bounds
        values = args["values"] or []
        written = 0
        for ri, r in enumerate(range(r1, r2 + 1)):
            row = values[ri] if ri < len(values) else []
            for ci, c in enumerate(range(c1, c2 + 1)):
                if ci < len(row):
                    s["cells"][f"{_idx_to_col(c)}{r}"] = row[ci]
                    written += 1
        s["modified_at"] = _now()
        return ok({"sheet_id": s["id"], "range": args["range"], "cells_written": written}), new_state

    if tool_name == "sheets_append_row":
        ok_args, missing = require(args, "sheet_id", "row")
        if not ok_args:
            return missing, new_state
        s = new_state["sheets"].get(args["sheet_id"])
        if s is None:
            return err("not_found", f"Sheet not found: {args['sheet_id']}"), app_state
        # Determine next free row.
        max_row = 0
        for ref in s["cells"]:
            parsed = _parse_a1(ref)
            if parsed and parsed[1] > max_row:
                max_row = parsed[1]
        target_row = max_row + 1
        row = args["row"] or []
        for ci, value in enumerate(row, 1):
            s["cells"][f"{_idx_to_col(ci)}{target_row}"] = value
        s["modified_at"] = _now()
        return ok({"sheet_id": s["id"], "row": target_row, "cells_written": len(row)}), new_state

    if tool_name == "sheets_compute_formula":
        ok_args, missing = require(args, "sheet_id", "formula")
        if not ok_args:
            return missing, app_state
        s = sheets.get(args["sheet_id"])
        if s is None:
            return err("not_found", f"Sheet not found: {args['sheet_id']}"), app_state
        value, error = _eval_formula(args["formula"], s.get("cells", {}))
        if error:
            return err("formula_error", error, formula=args["formula"]), app_state
        return ok({"sheet_id": s["id"], "formula": args["formula"], "value": value}), app_state

    return err("unknown_tool", f"Unknown sheets tool: {tool_name}"), app_state
