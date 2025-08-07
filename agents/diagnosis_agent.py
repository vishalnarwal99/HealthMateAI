from utils.watsonx_client import generate

def run_diagnosis(symptom_data_json: str) -> str:
    prompt = f"""
Based on the following symptoms JSON: {symptom_data_json},
List the top 3 possible conditions (not a diagnosis), and what the user should do next.

Format:
{{
  "conditions": [...],
  "advice": "..."
}}
Return only the JSON.
"""
    return generate(prompt)
