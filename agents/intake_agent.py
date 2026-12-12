from typing import Any
from utils.watsonx_client import generate


def _format_profile(profile: dict[str, Any] | None) -> str:
    if not profile:
        return ""
    parts = []
    if profile.get("age_group"):
        parts.append(f"Age group: {profile['age_group']}")
    if profile.get("health_notes"):
        parts.append(f"Health/dietary context: {profile['health_notes']}")
    return "\nUser Context: " + "; ".join(parts) if parts else ""


def run_symptoms_intake(user_input: str, profile: dict[str, Any] | None = None) -> str:
    context_line = _format_profile(profile)
    prompt = f"""
You are a health assistant. A user says: "{user_input}"{context_line}
Summarize the reported symptoms clearly in JSON format:
{{
  "symptoms": [...],
  "duration": "...",
  "severity": "mild | moderate | severe",
  "follow_up_questions": [...]
}}
Return only the JSON.
"""
    return generate(prompt)
