import json
from utils.watsonx_client import generate

LOG_FILE = "data/user_logs.json"

def read_logs():
    try:
        with open(LOG_FILE, "r") as f:
            return json.load(f)
    except FileNotFoundError:
        return []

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
