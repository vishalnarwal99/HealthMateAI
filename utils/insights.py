from collections import Counter
from typing import Any

from utils.json_parser import parse_agent_json


def compute_wellness_insights(logs: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate symptom frequency, severity trends, and feedback learnings across saved check-ins."""
    severity_counts: dict[str, int] = {"Mild": 0, "Moderate": 0, "Severe": 0}
    symptom_counter: Counter[str] = Counter()
    feedback_items: list[dict[str, str]] = []
    reflections_count = 0

    for rec in logs:
        symptoms_obj = parse_agent_json(rec.get("symptoms"), default={})
        sev = str(symptoms_obj.get("severity", "mild")).strip().lower()
        if "severe" in sev:
            severity_counts["Severe"] += 1
        elif "moderate" in sev:
            severity_counts["Moderate"] += 1
        else:
            severity_counts["Mild"] += 1

        for sym in symptoms_obj.get("symptoms") or []:
            cleaned = str(sym).strip().lower()
            if cleaned:
                symptom_counter[cleaned] += 1

        fb = str(rec.get("feedback") or "").strip()
        if fb:
            feedback_items.append(
                {
                    "timestamp": str(rec.get("timestamp") or ""),
                    "rating": str(rec.get("feedback_rating") or ""),
                    "feedback": fb,
                }
            )

        refl = parse_agent_json(rec.get("reflection"), default={}) if rec.get("reflection") else {}
        if refl.get("reflection"):
            reflections_count += 1

    top_symptoms = [
        {"symptom": name.title(), "count": count}
        for name, count in symptom_counter.most_common(8)
    ]

    return {
        "total_sessions": len(logs),
        "severity_counts": severity_counts,
        "top_symptoms": top_symptoms,
        "feedback_count": len(feedback_items),
        "reflections_count": reflections_count,
        "recent_feedback": list(reversed(feedback_items[-5:])),
    }
