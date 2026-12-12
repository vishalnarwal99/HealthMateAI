from typing import Any
from utils.watsonx_client import generate


def run_diagnosis(symptom_data_json: str, profile: dict[str, Any] | None = None) -> str:
    context = ""
    if profile:
        notes = []
        if profile.get("age_group"):
            notes.append(f"Age group: {profile['age_group']}")
        if profile.get("health_notes"):
            notes.append(f"Notes: {profile['health_notes']}")
        if notes:
            context = f"\nUser Context: {'; '.join(notes)}"

    prompt = f"""
Based on the following symptoms JSON: {symptom_data_json},{context}
List the top 3 possible conditions (not a diagnosis), and what the user should do next.

Format:
{{
  "conditions": [...],
  "advice": "..."
}}
Return only the JSON.
"""
    return generate(prompt)
