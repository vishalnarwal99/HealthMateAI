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


def run_intake_followup(
    messages: list[dict[str, str]],
    profile: dict[str, Any] | None = None,
) -> str:
    """Ask a concise clarifying follow-up question during conversational intake."""
    context_line = _format_profile(profile)
    user_turns = sum(1 for m in messages if m.get("role") == "user")
    transcript = "\n".join(
        f"{m.get('role', 'user').title()}: {m.get('content', '').strip()}"
        for m in messages
        if m.get("content", "").strip()
    )

    prompt = f"""
You are a warm, careful AI health intake assistant conducting a brief pre-triage check-in.
TURN_NUMBER: {user_turns}{context_line}

CONVERSATION:
{transcript}

TASK:
If TURN_NUMBER >= 2 or you already know the symptoms, approximate duration, and severity, set "ready_for_triage" to true and write a short reassuring transition message.
Otherwise, ask ONE concise, empathetic clarifying question (focusing on duration, severity, or key accompanying signs) and offer 3 short clickable quick_replies the user might choose from.

Return ONLY valid JSON in this exact format:
{{
  "ready_for_triage": false,
  "assistant_message": "...",
  "quick_replies": ["...", "...", "..."]
}}
"""
    return generate(prompt)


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
