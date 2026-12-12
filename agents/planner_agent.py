from typing import Any
from utils.logger import load_logs
from utils.watsonx_client import generate


def run_planner_agent(
    daily_plan_json: str,
    profile: dict[str, Any] | None = None,
    past_feedback: list[str] | None = None,
) -> str:
    routine_line = ""
    if profile:
        wake = profile.get("wake_time", "07:30")
        bed = profile.get("bed_time", "22:30")
        routine_line = f"\nUser Routine: Wake at {wake}, Bedtime at {bed}"

    if past_feedback is None:
        logs = load_logs()
        recent_fb = [
            str(e.get("feedback", "")).strip()
            for e in logs
            if str(e.get("feedback", "")).strip()
        ][-3:]
    else:
        recent_fb = [f.strip() for f in past_feedback if f and f.strip()][-3:]

    feedback_line = (
        "\nPast Schedule Feedback: " + " | ".join(recent_fb)
        if recent_fb
        else ""
    )

    prompt = f"""
Take the following daily health plan and convert it into a schedule with times.{routine_line}{feedback_line}

Daily Plan: {daily_plan_json}

Format:
{{
  "schedule": [
    "08:00 AM - Eat healthy breakfast",
    "09:00 AM - Walk for 30 minutes"
  ]
}}
Return only the JSON.
"""
    return generate(prompt)
