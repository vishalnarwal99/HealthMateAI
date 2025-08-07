from utils.watsonx_client import generate

def run_planner_agent(daily_plan_json: str) -> str:
    prompt = f"""
Take the following daily health plan and convert it into a schedule with times.

Daily Plan: {daily_plan_json}

Format:
{{
  "schedule": [
    "08:00 AM - Eat healthy breakfast",
    "09:00 AM - Walk for 30 minutes",
    ...
  ]
}}
Return only the JSON.
"""
    return generate(prompt)
