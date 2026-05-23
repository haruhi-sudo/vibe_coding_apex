"""APEX env loader.

Loads ``apex/.env`` first, then ``apex/.local.env`` (which OVERRIDES values
from .env). Both files are simple ``KEY=VALUE`` lines; ``#`` starts a comment;
surrounding single/double quotes around the value are stripped; blank lines
ignored.

Why a custom loader (instead of python-dotenv)?
- Zero extra dependency for the apex/ subtree.
- Predictable, explicit override semantics: ``.local.env`` always wins.

Typical usage from a ``run_*.py`` entrypoint::

    from apex.functions.env_loader import load_apex_env
    load_apex_env()
"""
from __future__ import annotations

import os
from typing import Dict, List, Optional, Tuple


# Resolve apex/ root once: this file lives at apex/functions/env_loader.py
_APEX_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_ENV_FILE = os.path.join(_APEX_ROOT, ".env")
DEFAULT_LOCAL_ENV_FILE = os.path.join(_APEX_ROOT, ".local.env")


def _parse_env_file(path: str) -> List[Tuple[str, str]]:
    """Parse a dotenv-style file. Returns ordered ``[(key, value), ...]``.

    - Ignores blank lines and lines starting with ``#``.
    - Strips an optional leading ``export`` keyword.
    - Strips matching surrounding single or double quotes around the value.
    - Lines without ``=`` are silently skipped.
    """
    pairs: List[Tuple[str, str]] = []
    if not os.path.isfile(path):
        return pairs
    with open(path, "r", encoding="utf-8") as f:
        for raw in f:
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith("export "):
                line = line[len("export "):].lstrip()
            if "=" not in line:
                continue
            key, _, value = line.partition("=")
            key = key.strip()
            value = value.strip()
            # Strip inline comment if value is unquoted: "foo # comment"
            if value and value[0] not in ("'", '"'):
                hash_idx = value.find(" #")
                if hash_idx != -1:
                    value = value[:hash_idx].rstrip()
            # Strip matching surrounding quotes
            if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
                value = value[1:-1]
            if not key:
                continue
            pairs.append((key, value))
    return pairs


def load_apex_env(
    env_file: Optional[str] = None,
    local_env_file: Optional[str] = None,
    *,
    verbose: bool = True,
) -> Dict[str, str]:
    """Load apex/.env then apex/.local.env into ``os.environ``.

    .local.env values OVERRIDE values defined in .env (and also override any
    pre-existing values already in ``os.environ`` — this is what callers want
    when they explicitly opt in to "use the keys in apex/.local.env").

    Returns the merged ``{key: value}`` dict actually applied.
    """
    env_path = env_file or DEFAULT_ENV_FILE
    local_path = local_env_file or DEFAULT_LOCAL_ENV_FILE

    merged: Dict[str, str] = {}

    base_pairs = _parse_env_file(env_path)
    for k, v in base_pairs:
        merged[k] = v

    local_pairs = _parse_env_file(local_path)
    for k, v in local_pairs:
        merged[k] = v  # .local.env wins

    # Push into the process environment (override existing entries).
    for k, v in merged.items():
        os.environ[k] = v

    if verbose:
        base_present = os.path.isfile(env_path)
        local_present = os.path.isfile(local_path)
        print(
            f"[apex/env] loaded {len(base_pairs)} from {env_path}"
            f" ({'ok' if base_present else 'missing'}); "
            f"{len(local_pairs)} from {local_path}"
            f" ({'ok' if local_present else 'missing'}); "
            f"{len(merged)} key(s) now in environ"
        )

    return merged
