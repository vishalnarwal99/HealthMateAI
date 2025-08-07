from utils.watsonx_client import generate

def run_symptoms_intake(user_input: str) -> str:
    prompt = f"""
You are a health assistant. A user says: "{user_input}"
Ask follow-up questions to clarify symptoms, then summarize in JSON format:
{{
  "symptoms": [...],
  "duration": "...",
  "severity": "mild | moderate | severe"
}}
Return only the JSON.
"""
    return generate(prompt)
