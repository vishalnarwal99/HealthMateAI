import json
import os
import re
from datetime import datetime, timedelta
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


def is_demo_mode() -> bool:
    """Return True when running with the built-in local demo engine instead of IBM watsonx.ai."""
    return _get_model() is None


def get_runtime_mode() -> str:
    """Human-readable label describing the active inference backend."""
    if is_demo_mode():
        return "Local Demo Mode"
    return f"IBM watsonx.ai ({MODEL_ID})"


def _extract_duration(text: str) -> str:
    patterns = [
        r"\b(?:for\s+)?(?:the\s+past\s+|last\s+)?\d+\s*(?:hours?|hrs?|days?|weeks?|months?)\b",
        r"\b(?:since\s+(?:yesterday|last\s+night|this\s+morning|monday|tuesday|wednesday|thursday|friday|saturday|sunday))\b",
        r"\b(?:a\s+couple\s+of\s+days|a\s+few\s+days|all\s+day|all\s+week|overnight|today|yesterday)\b",
    ]
    for pat in patterns:
        match = re.search(pat, text, re.IGNORECASE)
        if match:
            return match.group(0).strip()
    return "Not explicitly stated (estimated 1-3 days)"


def _extract_severity(text: str) -> str:
    lower = text.lower()
    if any(w in lower for w in ("severe", "intense", "unbearable", "extreme", "terrible", "sharp", "debilitating")):
        return "severe"
    if any(w in lower for w in ("moderate", "persistent", "throbbing", "worsening", "constant", "aching", "burning")):
        return "moderate"
    return "mild"


def _detect_theme(text: str) -> str:
    lower = text.lower()
    if any(w in lower for w in ("throat", "cough", "congestion", "runny nose", "sinus", "fever", "chills", "cold", "flu")):
        return "respiratory"
    if any(w in lower for w in ("sleep", "insomnia", "tired", "fatigue", "exhausted", "groggy", "awake", "drowsy")):
        return "sleep_fatigue"
    if any(w in lower for w in ("headache", "migraine", "eye strain", "screen", "temple", "dizzy")):
        return "headache"
    if any(w in lower for w in ("stomach", "nausea", "bloating", "indigestion", "acid", "cramps", "diarrhea", "appetite")):
        return "digestive"
    if any(w in lower for w in ("stress", "anxious", "anxiety", "overwhelmed", "racing thoughts", "panic", "burnout")):
        return "stress"
    if any(w in lower for w in ("back", "neck", "shoulder", "muscle", "joint", "stiff", "soreness", "posture")):
        return "musculoskeletal"
    return "general"


def _format_clock(dt: datetime) -> str:
    return dt.strftime("%I:%M %p")


def _parse_hhmm(value: str, fallback_h: int, fallback_m: int) -> datetime:
    base = datetime(2026, 1, 1, fallback_h, fallback_m)
    try:
        parsed = datetime.strptime(value.strip(), "%H:%M")
        return base.replace(hour=parsed.hour, minute=parsed.minute)
    except ValueError:
        return base


def _mock_intake(prompt: str) -> str:
    match = re.search(r'A user says: "(.*?)"', prompt, re.DOTALL)
    raw_text = match.group(1).strip() if match else ""
    parts = [
        p.strip(" .")
        for p in re.split(r"[,;\n]+|\band\b|\bwith\b", raw_text)
        if p.strip(" .") and len(p.strip(" .")) > 2
    ]
    symptoms = parts[:5] if parts else ["mild fatigue", "general discomfort"]
    theme = _detect_theme(raw_text)

    follow_ups = {
        "respiratory": [
            "Do you have a measured fever above 100.4°F (38°C)?",
            "Are you experiencing any shortness of breath or body aches?",
        ],
        "sleep_fatigue": [
            "How many hours of uninterrupted sleep have you averaged this week?",
            "Do you consume caffeine or use screens within 2 hours of bedtime?",
        ],
        "headache": [
            "Is the pain localized to one side, around your eyes, or across your forehead?",
            "Are you noticing light sensitivity, dehydration, or long screen sessions?",
        ],
        "digestive": [
            "Did symptoms start shortly after a specific meal or new food?",
            "Are you able to keep fluids down comfortably?",
        ],
        "stress": [
            "Have you noticed physical tension like jaw clenching or a racing pulse?",
            "Are specific work or personal triggers making symptoms peak at certain times?",
        ],
        "musculoskeletal": [
            "Did the soreness follow an injury, heavy lifting, or long periods sitting?",
            "Does gentle stretching ease the stiffness or make it sharper?",
        ],
        "general": [
            "Have the symptoms been gradually improving, staying steady, or getting worse?",
            "Are you currently taking any medications or supplements for relief?",
        ],
    }

    return json.dumps(
        {
            "symptoms": symptoms,
            "duration": _extract_duration(raw_text),
            "severity": _extract_severity(raw_text),
            "follow_up_questions": follow_ups[theme],
        },
        indent=2,
    )


def _mock_diagnosis(prompt: str) -> str:
    diag_section = prompt.split("List the top 3 possible conditions", 1)[0]
    theme = _detect_theme(diag_section)
    presets = {
        "respiratory": {
            "conditions": [
                "Viral upper respiratory infection (common cold)",
                "Seasonal or environmental allergic rhinitis",
                "Mild sinus irritation or post-nasal drip",
            ],
            "advice": (
                "Prioritize rest, warm fluids, and humidified air while monitoring your temperature. "
                "Seek medical care if fever climbs high, symptoms last beyond 7–10 days, or breathing becomes difficult."
            ),
        },
        "sleep_fatigue": {
            "conditions": [
                "Sleep debt or circadian rhythm disruption",
                "Mild dehydration or midday blood-sugar dip",
                "Elevated daily stress or low iron / vitamin D levels",
            ],
            "advice": (
                "Anchor a consistent wake/sleep schedule, get morning daylight exposure, and cut caffeine after early afternoon. "
                "If persistent fatigue lasts more than 2 weeks, ask a clinician about routine bloodwork."
            ),
        },
        "headache": {
            "conditions": [
                "Tension-type headache from stress or neck/shoulder tightness",
                "Digital eye strain from prolonged screen exposure",
                "Mild dehydration or skipped meals",
            ],
            "advice": (
                "Hydrate steadily, follow the 20-20-20 screen break rule, and rest your neck and eyes in a dimly lit room. "
                "Consult a doctor if headaches become frequent, sudden, or interfere with daily life."
            ),
        },
        "digestive": {
            "conditions": [
                "Mild acid reflux or dietary indigestion",
                "Short-term viral gastroenteritis or food sensitivity",
                "Stress-related gastrointestinal discomfort",
            ],
            "advice": (
                "Stick to smaller, bland meals, sip water or electrolyte fluids slowly, and avoid spicy, greasy, or late-night foods. "
                "Seek care for severe abdominal pain, persistent vomiting, or signs of dehydration."
            ),
        },
        "stress": {
            "conditions": [
                "Acute stress overload or nervous system fatigue",
                "Mild generalized anxiety response",
                "Sleep-deprivation amplified irritability and tension",
            ],
            "advice": (
                "Build brief recovery pauses into your day using slow breathing, light movement, and reduced stimulant intake. "
                "If anxiety feels persistent or interferes with work or sleep, consider speaking with a healthcare or mental health professional."
            ),
        },
        "musculoskeletal": {
            "conditions": [
                "Postural muscle strain (desk or ergonomic tightness)",
                "Delayed-onset muscle soreness or overuse",
                "Localized joint stiffness from prolonged inactivity",
            ],
            "advice": (
                "Alternate gentle mobility work with posture resets, apply warm compresses to tight muscles, and avoid heavy strain until soreness eases. "
                "See a clinician if pain radiates, causes numbness, or doesn't improve within a week."
            ),
        },
        "general": {
            "conditions": [
                "Mild dehydration or recovery fatigue",
                "Lifestyle stress and irregular rest patterns",
                "Early non-specific viral malaise",
            ],
            "advice": (
                "Focus on steady hydration, balanced nutrition, gentle movement, and restorative sleep over the next 48 hours. "
                "Consult a healthcare professional if symptoms worsen, intensify, or persist."
            ),
        },
    }
    return json.dumps(presets[theme], indent=2)


def _mock_behavior_coach(prompt: str) -> str:
    summary_section = prompt.split("Plan should include", 1)[0]
    theme = _detect_theme(summary_section)
    lower = summary_section.lower()

    if "light" in lower:
        exercise_item = "Exercise: 15-minute gentle walk or light mobility stretching"
    elif "active" in lower:
        exercise_item = "Exercise: 30-minute moderate brisk walk plus 10 minutes of mobility work"
    else:
        exercise_item = "Exercise: 20-minute outdoor walk and gentle posture stretches"

    diet_map = {
        "respiratory": "Diet: Sip warm herbal tea or broth and drink 8+ glasses of water with vitamin-C rich produce",
        "digestive": "Diet: Eat smaller, gentle meals (oats, bananas, steamed veggies) and sip water steadily",
        "headache": "Diet: Drink 8 glasses of water, eat regular protein-rich meals, and limit excess caffeine",
        "sleep_fatigue": "Diet: Eat a protein-rich breakfast, stay hydrated, and stop caffeine after 2:00 PM",
        "stress": "Diet: Choose whole foods with steady complex carbs, magnesium-rich greens, and cut back on caffeine",
        "musculoskeletal": "Diet: Prioritize lean protein, leafy greens, omega-3 rich foods, and consistent hydration",
        "general": "Diet: Drink 8 glasses of water and include 3 colorful servings of vegetables today",
    }

    sleep_map = {
        "sleep_fatigue": "Sleep: Aim for 8 hours in a cool, dark room with a 45-minute screen-free wind-down",
        "headache": "Sleep: Dim screens 60 minutes before bed and rest in a quiet room for 7–8 hours",
        "stress": "Sleep: Write a 3-line brain dump before bed and protect a full 7.5–8 hour sleep window",
    }
    sleep_item = sleep_map.get(
        theme,
        "Sleep: Aim for 7–8 hours of consistent rest and avoid bright screens 30 minutes before bed",
    )

    stress_map = {
        "headache": "Stress reduction: Take 20-20-20 eye breaks every hour plus 5 minutes of neck/shoulder release",
        "stress": "Stress reduction: Practice two 5-minute box-breathing sessions (4s in, 4s hold, 4s out, 4s hold)",
        "musculoskeletal": "Stress reduction: Stand up every 45 minutes for 2 minutes of shoulder rolls and slow breathing",
    }
    stress_item = stress_map.get(
        theme,
        "Stress reduction: Spend 10 minutes on slow deep breathing or a quiet screen-free reset",
    )

    notes_match = re.search(r"Dietary/health notes:\s*([^\n;]+)", prompt)
    extra_items = []
    if notes_match:
        note = notes_match.group(1).strip()
        if note:
            extra_items.append(f"Personalization: Keep your noted context in mind ({note}) when selecting meals and pacing")

    plan = [diet_map[theme], exercise_item, sleep_item, stress_item, *extra_items]
    return json.dumps({"daily_plan": plan}, indent=2)


def _mock_planner(prompt: str) -> str:
    wake_match = re.search(r"Wake at\s*(\d{1,2}:\d{2})", prompt)
    bed_match = re.search(r"Bedtime at\s*(\d{1,2}:\d{2})", prompt)

    wake_dt = _parse_hhmm(wake_match.group(1), 7, 30) if wake_match else _parse_hhmm("07:30", 7, 30)
    bed_dt = _parse_hhmm(bed_match.group(1), 22, 30) if bed_match else _parse_hhmm("22:30", 22, 30)
    if bed_dt <= wake_dt + timedelta(hours=6):
        bed_dt = wake_dt + timedelta(hours=15)

    total_mins = int((bed_dt - wake_dt).total_seconds() // 60)

    def at_fraction(frac: float) -> str:
        raw_mins = int(round((total_mins * frac) / 15.0) * 15)
        return _format_clock(wake_dt + timedelta(minutes=raw_mins))

    schedule = [
        f"{_format_clock(wake_dt + timedelta(minutes=15))} - Hydrate with a full glass of water and get 10 minutes of daylight",
        f"{at_fraction(0.08)} - Balanced, nourishing breakfast aligned with your health plan",
        f"{at_fraction(0.24)} - Mid-morning hydration, posture reset, and 5-minute breathing pause",
        f"{at_fraction(0.42)} - Nutrient-dense lunch with vegetables and steady hydration",
        f"{at_fraction(0.60)} - Gentle outdoor walk and light stretching session",
        f"{at_fraction(0.78)} - Light, easy-to-digest dinner and caffeine-free herbal tea",
        f"{_format_clock(bed_dt - timedelta(minutes=45))} - Wind down: dim lights, put away screens, and do 5–10 minutes of deep breathing",
        f"{_format_clock(bed_dt)} - Bedtime for 7–8 hours of restorative sleep",
    ]
    return json.dumps({"schedule": schedule}, indent=2)


def _mock_reflector(prompt: str) -> str:
    match = re.search(r'- Feedback: "(.*?)"', prompt, re.DOTALL)
    feedback = match.group(1).strip() if match else ""
    history_match = re.search(r"RECENT HISTORY \(last (\d+) sessions\)", prompt)
    hist_count = int(history_match.group(1)) if history_match else 0

    feedback_note = (
        f'Your feedback ("{feedback}") has been captured for future personalization. '
        if feedback
        else ""
    )
    history_note = (
        f"Building on {hist_count} previous logged session(s), "
        if hist_count > 0
        else "For your first session, "
    )

    return json.dumps(
        {
            "reflection": (
                f"{feedback_note}{history_note}HealthMate AI can refine future check-ins by: "
                "(1) asking targeted follow-up questions about triggers and symptom changes, "
                "(2) adjusting exercise intensity based on your daily energy level, and "
                "(3) fine-tuning schedule blocks to match your work and meal routines."
            )
        },
        indent=2,
    )


def _mock_generate(prompt: str) -> str:
    if "You are an AI health reflection agent." in prompt:
        return _mock_reflector(prompt)

    if "Take the following daily health plan and convert it into a schedule with times." in prompt:
        return _mock_planner(prompt)

    if (
        "Summarize the reported symptoms clearly in JSON format" in prompt
        or "Ask follow-up questions to clarify symptoms" in prompt
    ):
        return _mock_intake(prompt)

    if "List the top 3 possible conditions" in prompt:
        return _mock_diagnosis(prompt)

    if "daily health plan" in prompt.lower():
        return _mock_behavior_coach(prompt)

    return json.dumps({"response": "Local demo response generated."}, indent=2)


def generate(prompt: str) -> str:
    model = _get_model()
    if model is None:
        return _mock_generate(prompt)
    return model.generate_text(prompt)
