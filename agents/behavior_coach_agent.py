from typing import Any
from utils.logger import load_logs
from utils.watsonx_client import generate


def _get_recent_feedback(past_feedback: list[str] | None = None, limit: int = 3) -> list[str]:
    if past_feedback is not None:
        return [f.strip() for f in past_feedback if f and f.strip()][-limit:]
    logs = load_logs()
    collected = [
        str(entry.get("feedback", "")).strip()
        for entry in logs
        if str(entry.get("feedback", "")).strip()
    ]
    return collected[-limit:]


def run_behavior_coach(
    diagnosis_summary: str,
    profile: dict[str, Any] | None = None,
    past_feedback: list[str] | None = None,
) -> str:
    prefs = []
    if profile:
        if profile.get("activity_level"):
            prefs.append(f"Activity level: {profile['activity_level']}")
        if profile.get("health_notes"):
            prefs.append(f"Dietary/health notes: {profile['health_notes']}")
    pref_line = f"\nPersonal Preferences: {'; '.join(prefs)}" if prefs else ""

    recent_fb = _get_recent_feedback(past_feedback)
    feedback_line = (
        "\nPast User Feedback (honor these preferences): " + " | ".join(recent_fb)
        if recent_fb
        else ""
    )

    prompt = f"""
Given the diagnosis summary: {diagnosis_summary}{pref_line}{feedback_line}

Create a daily health plan based on the summary above.

Plan should include checklist items for:
- Diet
- Exercise
- Sleep
- Stress reduction

Return in this format:
{{
  "daily_plan": [
    "Diet: Eat 3 servings of vegetables",
    "Exercise: 30-minute brisk walk",
    "Sleep: Sleep 7-8 hours",
    "Stress reduction: 5 minutes deep breathing"
  ]
}}
Return only the JSON.
"""
    return generate(prompt)
