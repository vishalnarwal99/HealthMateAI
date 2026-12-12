import json
import os
import re
from dotenv import load_dotenv

load_dotenv()

API_KEY = os.getenv("API_KEY")
PROJECT_ID = os.getenv("PROJECT_ID")
URL = os.getenv("URL")
MODEL_ID = "ibm/granite-3-8b-instruct"

_model = None
_model_initialized = False


def _get_model():
    global _model, _model_initialized
    if _model_initialized:
        return _model

    _model_initialized = True
    if not (API_KEY and PROJECT_ID and URL):
        return None

    try:
        from ibm_watsonx_ai.credentials import Credentials
        from ibm_watsonx_ai.foundation_models.schema import TextGenParameters
        from ibm_watsonx_ai.foundation_models import ModelInference
    except ImportError:
        return None

    credentials = Credentials(api_key=API_KEY, url=URL)
    parameters = TextGenParameters(
        decoding_method="greedy",
        temperature=0.2,
        max_new_tokens=512,
    )
    _model = ModelInference(
        model_id=MODEL_ID,
        project_id=PROJECT_ID,
        credentials=credentials,
        params=parameters,
    )
    return _model


def _mock_generate(prompt: str) -> str:
    if "Ask follow-up questions to clarify symptoms" in prompt:
        match = re.search(r'A user says: "(.*?)"', prompt, re.DOTALL)
        raw_text = match.group(1).strip() if match else ""
        parts = [p.strip(" .") for p in re.split(r"[,;\n]+|\band\b", raw_text) if p.strip(" .")]
        symptoms = parts[:5] if parts else ["mild headache", "fatigue"]
        return json.dumps(
            {
                "symptoms": symptoms,
                "duration": "2-3 days (demo estimate)",
                "severity": "mild",
            },
            indent=2,
        )

    if "List the top 3 possible conditions" in prompt:
        return json.dumps(
            {
                "conditions": [
                    "Tension headache or eye strain",
                    "Mild dehydration or fatigue",
                    "Early viral upper respiratory infection",
                ],
                "advice": (
                    "[Demo Mode] Rest, stay hydrated, and monitor your symptoms. "
                    "Consult a healthcare professional if symptoms worsen or persist."
                ),
            },
            indent=2,
        )

    if "create a daily health plan" in prompt:
        return json.dumps(
            {
                "daily_plan": [
                    "Diet: Drink 8 glasses of water and eat 3 servings of vegetables",
                    "Exercise: Take a gentle 20-minute walk outdoors",
                    "Sleep: Aim for 7-8 hours of uninterrupted rest with no screens 30 minutes before bed",
                    "Stress reduction: Practice 10 minutes of deep breathing or guided relaxation",
                ]
            },
            indent=2,
        )

    if "convert it into a schedule with times" in prompt:
        return json.dumps(
            {
                "schedule": [
                    "08:00 AM - Drink a full glass of water and eat a balanced breakfast",
                    "10:30 AM - Short hydration and stretch break",
                    "01:00 PM - Nutrient-rich lunch with vegetables",
                    "04:00 PM - 20-minute gentle walk outdoors",
                    "07:00 PM - Light dinner and herbal tea",
                    "09:30 PM - 10 minutes of deep breathing, dim lights, and put away screens",
                    "10:00 PM - Bedtime for 7-8 hours of rest",
                ]
            },
            indent=2,
        )

    if "AI health reflection agent" in prompt:
        match = re.search(r'- Feedback: "(.*?)"', prompt, re.DOTALL)
        feedback = match.group(1).strip() if match else ""
        note = f' Noted your feedback: "{feedback}".' if feedback else ""
        return json.dumps(
            {
                "reflection": (
                    f"[Demo Mode] Session completed smoothly.{note} "
                    "To improve future sessions, the intake agent can ask targeted follow-up questions "
                    "about symptom onset and triggers, and the planner can adapt times to your daily routine."
                )
            },
            indent=2,
        )

    return json.dumps({"response": "[Demo Mode] Mock response generated locally."}, indent=2)


def generate(prompt: str) -> str:
    model = _get_model()
    if model is None:
        return _mock_generate(prompt)
    return model.generate_text(prompt)
