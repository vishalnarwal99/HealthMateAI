from utils.watsonx_client import generate

def run_behavior_coach(diagnosis_summary: str) -> str:
    prompt = f"""
Given the diagnosis summary: {diagnosis_summary}, create a daily health plan.

Plan should include checklist items for:
- Diet
- Exercise
- Sleep
- Stress reduction

Return in this format:
{{
  "daily_plan": [
    "Eat 3 servings of vegetables",
    "30-minute brisk walk",
    "Sleep 7-8 hours",
    "5 minutes deep breathing"
  ]
}}
Return only the JSON.
"""
    return generate(prompt)
