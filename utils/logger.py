import json
import os
import tempfile
import uuid
from datetime import datetime, timezone
from typing import Any

LOG_FILE = "data/user_logs.json"


def _ensure_log_dir() -> None:
    parent = os.path.dirname(LOG_FILE)
    if parent:
        os.makedirs(parent, exist_ok=True)


def load_logs() -> list[dict[str, Any]]:
    """Safely load all logged sessions from disk."""
    if not os.path.exists(LOG_FILE):
        return []

    try:
        with open(LOG_FILE, "r", encoding="utf-8") as f:
            content = f.read().strip()
            if not content:
                return []
            data = json.loads(content)
            return data if isinstance(data, list) else []
    except (OSError, json.JSONDecodeError):
        return []


def save_logs(logs: list[dict[str, Any]]) -> None:
    """Atomically persist the full log list to prevent partial writes or JSON corruption."""
    _ensure_log_dir()
    parent = os.path.dirname(LOG_FILE) or "."
    fd, tmp_path = tempfile.mkstemp(prefix="user_logs_", suffix=".tmp", dir=parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(logs, f, indent=2, ensure_ascii=False)
        os.replace(tmp_path, LOG_FILE)
    except Exception:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass
        raise


def append_log(entry: dict[str, Any]) -> dict[str, Any]:
    """Append a single session record with a unique ID and UTC timestamp."""
    log_entry = {
        "id": entry.get("id") or uuid.uuid4().hex[:8],
        "timestamp": entry.get("timestamp") or datetime.now(timezone.utc).isoformat(),
        **entry,
    }
    logs = load_logs()
    logs.append(log_entry)
    save_logs(logs)
    return log_entry


def upsert_log(entry: dict[str, Any]) -> dict[str, Any]:
    """Insert a session record or update an existing one with the same ID."""
    entry_id = entry.get("id") or uuid.uuid4().hex[:8]
    log_entry = {
        "id": entry_id,
        "timestamp": entry.get("timestamp") or datetime.now(timezone.utc).isoformat(),
        **entry,
    }
    logs = load_logs()
    for idx, existing in enumerate(logs):
        if existing.get("id") == entry_id:
            logs[idx] = log_entry
            save_logs(logs)
            return log_entry
    logs.append(log_entry)
    save_logs(logs)
    return log_entry


def clear_logs() -> None:
    """Clear all saved session history."""
    save_logs([])
