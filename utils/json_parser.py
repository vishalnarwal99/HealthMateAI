import json
import re
from typing import Any


def parse_agent_json(raw: Any, default: dict[str, Any] | None = None) -> dict[str, Any]:
    """Safely parse JSON returned by an LLM agent, tolerating markdown fences or extra text."""
    fallback = dict(default) if default is not None else {}

    if isinstance(raw, dict):
        return raw

    if not isinstance(raw, str):
        return fallback

    cleaned = raw.strip()
    if not cleaned:
        return fallback

    # Strip ```json ... ``` or ``` ... ``` fences
    fence_match = re.search(r"```(?:json)?\s*(.*?)\s*```", cleaned, re.DOTALL | re.IGNORECASE)
    if fence_match:
        cleaned = fence_match.group(1).strip()

    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    # Try locating outermost JSON object braces
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end != -1 and end > start:
        candidate = cleaned[start : end + 1]
        try:
            parsed = json.loads(candidate)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            pass

    return fallback
