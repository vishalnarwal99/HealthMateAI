import json
from utils.logger import load_logs
from utils.watsonx_client import generate


def read_logs():
    return load_logs()


def run_reflector(symptoms: str, diagnosis: str, feedback: str) -> str:
    logs = read_logs()
    last_few_logs = logs[-5:] if logs else []

    prompt = f"""
You are an AI health reflection agent.

CURRENT SESSION:
- Symptoms: {symptoms}
- Diagnosis: {diagnosis}
- Feedback: "{feedback}"

RECENT HISTORY (last {len(last_few_logs)} sessions):
{json.dumps(last_few_logs, indent=2)}

Your task:
1. Reflect on how the session went.
2. Suggest ways the system could improve:
   - prompts
   - response handling
   - personalization or follow-ups

Format your response exactly like this:
{{
  "reflection": "..."
}}
Return only the JSON response.
"""

    return generate(prompt)
