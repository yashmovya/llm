"""
utils.py — Shared helpers for MOVYA Attendance Intelligence
"""

from __future__ import annotations

from datetime import datetime
from typing import Any


def safe_str_id(obj: Any) -> str:
    """Convert an ObjectId, {'$oid': ...} dict, or str to a plain string."""
    if obj is None:
        return ""
    # bson ObjectId (duck-typed so bson is not a hard dependency here)
    if hasattr(obj, "__class__") and type(obj).__name__ == "ObjectId":
        return str(obj)
    if isinstance(obj, dict):
        return str(obj.get("$oid", ""))
    return str(obj)


def safe_format_date(date_obj: Any) -> str:
    """
    Coerce any of these date representations to a 'YYYY-MM-DD HH:MM:SS' string:
      - datetime object
      - {'$date': '2026-02-13T09:01:00Z'}
      - epoch-milliseconds int/float
      - plain string (returned as-is)
    Returns 'N/A' for None / unknown types.
    """
    if date_obj is None:
        return "N/A"

    if isinstance(date_obj, datetime):
        return date_obj.strftime("%Y-%m-%d %H:%M:%S")

    if isinstance(date_obj, dict):
        raw = date_obj.get("$date")
        if raw is None:
            return str(date_obj)
        if isinstance(raw, str):
            try:
                dt = datetime.fromisoformat(raw.replace("Z", "+00:00"))
                return dt.strftime("%Y-%m-%d %H:%M:%S")
            except ValueError:
                return str(raw)
        if isinstance(raw, (int, float)):
            try:
                return datetime.fromtimestamp(raw / 1000).strftime("%Y-%m-%d %H:%M:%S")
            except Exception:
                return str(raw)

    if isinstance(date_obj, (int, float)):
        try:
            return datetime.fromtimestamp(date_obj / 1000).strftime("%Y-%m-%d %H:%M:%S")
        except Exception:
            return str(date_obj)

    return str(date_obj)


def safe_get(obj: dict | None, key: str, default: Any = None) -> Any:
    """Get a value from a dict, returning *default* when obj is None or key absent."""
    if obj is None:
        return default
    return obj.get(key, default)
