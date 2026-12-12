from typing import Any
from utils.watsonx_client import generate


def run_behavior_coach(diagnosis_summary: str, profile: dict[str, Any] | None = None) -> str:
    prefs = []
    if profile:
        if profile.get("activity_level"):
            prefs.append(f"Activity level: {profile['activity_level']}")
        if profile.get("health_notes"):
            prefs.append(f"Dietary/health notes: {profile['health_notes']}")
    pref_line = f"\nPersonal Preferences: {'; '.join(prefs)}\n" if prefs else "\n"

    prompt = f"""
Given the diagnosis summary: {diagnosis_summary}{pref_line}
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
