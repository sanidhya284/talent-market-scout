"""Tiny on-disk cache for jobs-API responses, so reruns and demos do not spend scarce API calls.
Keys never contain credentials. Only successful responses are stored."""
from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path

from scout import config


def _path(key: str) -> Path:
    return Path(config.JOBS_CACHE_DIR) / (hashlib.sha256(key.encode()).hexdigest() + ".json")


def enabled() -> bool:
    return bool(config.JOBS_CACHE_DIR)


def get(key: str):
    if not enabled():
        return None
    p = _path(key)
    try:
        if time.time() - p.stat().st_mtime > config.JOBS_CACHE_HOURS * 3600:
            return None
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def put(key: str, value) -> None:
    if not enabled():
        return
    p = _path(key)
    try:
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps(value), encoding="utf-8")
        os.replace(tmp, p)                      # atomic: a crash never leaves a half-written file
    except OSError:
        pass                                    # a cache problem must never break a run


def bump_usage(provider: str) -> int:
    """Count live (non-cached) API calls per provider per calendar month, so a small monthly quota stays visible.
    Returns this month's count. Best effort: a counter problem must never break a run."""
    if not enabled():
        return 0
    p = Path(config.JOBS_CACHE_DIR) / f"usage-{provider}-{time.strftime('%Y-%m')}.count"
    try:
        n = int(p.read_text()) + 1 if p.exists() else 1
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(str(n))
        return n
    except (OSError, ValueError):
        return 0
