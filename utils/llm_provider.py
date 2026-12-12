import json
import os
import re
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any

import requests
from dotenv import load_dotenv

load_dotenv()


class ProviderError(RuntimeError):
    """Raised when a configured live LLM provider fails to respond."""


PROVIDER_META: dict[str, dict[str, str]] = {
    "demo": {
        "label": "Local Demo Mode",
        "default_model": "symptom-aware-local",
        "description": "Zero-config local mock engine (great for UI previews & offline testing).",
    },
    "gemini": {
        "label": "Google Gemini",
        "default_model": "gemini-2.5-flash",
        "description": "Fast cloud inference via Google Gemini REST API (GEMINI_API_KEY).",
    },
    "openai": {
        "label": "OpenAI / Compatible",
        "default_model": "gpt-4o-mini",
        "description": "OpenAI or OpenAI-compatible endpoint (OPENAI_API_KEY).",
    },
    "ollama": {
        "label": "Local Ollama (Private)",
        "default_model": "llama3.2",
        "description": "100% private local models via Ollama (http://localhost:11434).",
    },
    "watsonx": {
        "label": "IBM watsonx.ai",
        "default_model": "ibm/granite-3-8b-instruct",
        "description": "Original IBM watsonx.ai Granite backend (API_KEY, PROJECT_ID, URL).",
    },
}


@dataclass
class LLMConfig:
    provider: str = "demo"
    model: str = "symptom-aware-local"
    api_key: str = ""
    base_url: str = ""
    project_id: str = ""
    temperature: float = 0.2
    max_tokens: int = 700
    fallback_to_demo: bool = True

    @property
    def display_name(self) -> str:
        meta = PROVIDER_META.get(self.provider, PROVIDER_META["demo"])
        if self.provider == "demo":
            return meta["label"]
        return f"{meta['label']} ({self.model or meta['default_model']})"


def detect_default_config() -> LLMConfig:
    """Build the default LLMConfig from environment variables, falling back to Demo Mode."""
    explicit = (os.getenv("LLM_PROVIDER") or "").strip().lower()

    if explicit == "gemini" or (not explicit and os.getenv("GEMINI_API_KEY")):
        return LLMConfig(
            provider="gemini",
            model=os.getenv("GEMINI_MODEL", PROVIDER_META["gemini"]["default_model"]),
            api_key=os.getenv("GEMINI_API_KEY", ""),
        )

    if explicit == "openai" or (not explicit and os.getenv("OPENAI_API_KEY")):
        return LLMConfig(
            provider="openai",
            model=os.getenv("OPENAI_MODEL", PROVIDER_META["openai"]["default_model"]),
            api_key=os.getenv("OPENAI_API_KEY", ""),
            base_url=os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1"),
        )

    if explicit == "ollama":
        return LLMConfig(
            provider="ollama",
            model=os.getenv("OLLAMA_MODEL", PROVIDER_META["ollama"]["default_model"]),
            base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
        )

    if explicit == "watsonx" or (
        not explicit and os.getenv("API_KEY") and os.getenv("PROJECT_ID") and os.getenv("URL")
    ):
        return LLMConfig(
            provider="watsonx",
            model=os.getenv("WATSONX_MODEL", PROVIDER_META["watsonx"]["default_model"]),
            api_key=os.getenv("API_KEY", ""),
            base_url=os.getenv("URL", ""),
            project_id=os.getenv("PROJECT_ID", ""),
        )

    return LLMConfig(provider="demo", model=PROVIDER_META["demo"]["default_model"])


_active_config: LLMConfig = detect_default_config()
_last_fallback_notice: str = ""


def get_active_config() -> LLMConfig:
    return _active_config


def set_active_config(config: LLMConfig) -> None:
    global _active_config, _last_fallback_notice
    _active_config = config
    _last_fallback_notice = ""


def pop_fallback_notice() -> str:
    """Return and clear the latest live-provider fallback warning, if any."""
    global _last_fallback_notice
    msg = _last_fallback_notice
    _last_fallback_notice = ""
    return msg


def is_demo_mode(config: LLMConfig | None = None) -> bool:
    cfg = config or _active_config
    if cfg.provider == "demo":
        return True
    if cfg.provider in ("gemini", "openai") and not cfg.api_key.strip():
        return True
    if cfg.provider == "watsonx" and not (cfg.api_key.strip() and cfg.project_id.strip() and cfg.base_url.strip()):
        return True
    return False


def get_runtime_mode(config: LLMConfig | None = None) -> str:
    cfg = config or _active_config
    if is_demo_mode(cfg):
        return PROVIDER_META["demo"]["label"]
    return cfg.display_name


def list_ollama_models(base_url: str = "http://localhost:11434") -> list[str]:
    """Query a local Ollama server for available model tags."""
    url = f"{base_url.rstrip('/')}/api/tags"
    try:
        resp = requests.get(url, timeout=3)
        resp.raise_for_status()
        data = resp.json()
        return [m.get("name", "") for m in data.get("models", []) if m.get("name")]
    except Exception:
        return []


def test_connection(config: LLMConfig) -> tuple[bool, str]:
    """Verify connectivity and credentials for the given provider configuration."""
    if config.provider == "demo":
        return True, "Local Demo Mode is ready (no external credentials required)."

    if config.provider == "ollama":
        base = (config.base_url or "http://localhost:11434").rstrip("/")
        try:
            resp = requests.get(f"{base}/api/tags", timeout=4)
            resp.raise_for_status()
            models = [m.get("name", "") for m in resp.json().get("models", []) if m.get("name")]
            if not models:
                return True, f"Connected to Ollama at {base}, but no models are pulled yet (run `ollama pull {config.model}`)."
            sample = ", ".join(models[:5])
            return True, f"Connected to Ollama at {base}. Available models: {sample}"
        except Exception as exc:
            return False, f"Could not reach Ollama at {base}: {exc}"

    if config.provider == "gemini":
        if not config.api_key.strip():
            return False, "Enter a Google Gemini API key (or set GEMINI_API_KEY in .env)."
        try:
            out = _call_gemini("Reply with OK.", config, max_tokens_override=16)
            return True, f"Connected to Google Gemini ({config.model}). Response: {out.strip()[:40]}"
        except Exception as exc:
            return False, str(exc)

    if config.provider == "openai":
        if not config.api_key.strip():
            return False, "Enter an OpenAI API key (or set OPENAI_API_KEY in .env)."
        try:
            out = _call_openai("Reply with OK.", config, max_tokens_override=16)
            return True, f"Connected to OpenAI ({config.model}). Response: {out.strip()[:40]}"
        except Exception as exc:
            return False, str(exc)

    if config.provider == "watsonx":
        if not (config.api_key.strip() and config.project_id.strip() and config.base_url.strip()):
            return False, "IBM watsonx.ai requires API_KEY, PROJECT_ID, and URL."
        try:
            out = _call_watsonx("Reply with OK.", config, max_tokens_override=16)
            return True, f"Connected to IBM watsonx.ai ({config.model}). Response: {out.strip()[:40]}"
        except Exception as exc:
            return False, str(exc)

    return False, f"Unknown provider: {config.provider}"


# ---------------------------------------------------------------------------
# Live Provider Clients (REST + optional watsonx SDK)
# ---------------------------------------------------------------------------
def _call_gemini(prompt: str, config: LLMConfig, max_tokens_override: int | None = None) -> str:
    model = (config.model or PROVIDER_META["gemini"]["default_model"]).strip()
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    payload = {
        "contents": [{"role": "user", "parts": [{"text": prompt}]}],
        "generationConfig": {
            "temperature": config.temperature,
            "maxOutputTokens": max_tokens_override or config.max_tokens,
        },
    }
    resp = requests.post(url, params={"key": config.api_key.strip()}, json=payload, timeout=30)
    if not resp.ok:
        detail = resp.text[:220]
        raise ProviderError(f"Gemini HTTP {resp.status_code}: {detail}")
    data = resp.json()
    try:
        parts = data["candidates"][0]["content"]["parts"]
        return "".join(p.get("text", "") for p in parts).strip()
    except (KeyError, IndexError, TypeError) as exc:
        raise ProviderError(f"Unexpected Gemini response payload: {exc}") from exc


def _call_openai(prompt: str, config: LLMConfig, max_tokens_override: int | None = None) -> str:
    base = (config.base_url or "https://api.openai.com/v1").rstrip("/")
    model = (config.model or PROVIDER_META["openai"]["default_model"]).strip()
    url = f"{base}/chat/completions"
    headers = {
        "Authorization": f"Bearer {config.api_key.strip()}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": model,
        "messages": [
            {
                "role": "system",
                "content": "You are HealthMate AI, a careful wellness assistant. Always return valid JSON when requested.",
            },
            {"role": "user", "content": prompt},
        ],
        "temperature": config.temperature,
        "max_tokens": max_tokens_override or config.max_tokens,
    }
    resp = requests.post(url, headers=headers, json=payload, timeout=30)
    if not resp.ok:
        raise ProviderError(f"OpenAI HTTP {resp.status_code}: {resp.text[:220]}")
    data = resp.json()
    try:
        return data["choices"][0]["message"]["content"].strip()
    except (KeyError, IndexError, TypeError) as exc:
        raise ProviderError(f"Unexpected OpenAI response payload: {exc}") from exc


def _call_ollama(prompt: str, config: LLMConfig, max_tokens_override: int | None = None) -> str:
    base = (config.base_url or "http://localhost:11434").rstrip("/")
    model = (config.model or PROVIDER_META["ollama"]["default_model"]).strip()
    url = f"{base}/api/chat"
    payload = {
        "model": model,
        "stream": False,
        "messages": [
            {
                "role": "system",
                "content": "You are HealthMate AI, a careful wellness assistant. Always return valid JSON when requested.",
            },
            {"role": "user", "content": prompt},
        ],
        "options": {
            "temperature": config.temperature,
            "num_predict": max_tokens_override or config.max_tokens,
        },
    }
    resp = requests.post(url, json=payload, timeout=60)
    if not resp.ok:
        raise ProviderError(f"Ollama HTTP {resp.status_code}: {resp.text[:220]}")
    data = resp.json()
    try:
        return data["message"]["content"].strip()
    except (KeyError, TypeError) as exc:
        raise ProviderError(f"Unexpected Ollama response payload: {exc}") from exc


def _call_watsonx(prompt: str, config: LLMConfig, max_tokens_override: int | None = None) -> str:
    try:
        from ibm_watsonx_ai.credentials import Credentials
        from ibm_watsonx_ai.foundation_models import ModelInference
        from ibm_watsonx_ai.foundation_models.schema import TextGenParameters
    except ImportError as exc:
        raise ProviderError(
            "The `ibm_watsonx_ai` package is not installed. Run `pip install ibm_watsonx_ai`."
        ) from exc

    credentials = Credentials(api_key=config.api_key.strip(), url=config.base_url.strip())
    parameters = TextGenParameters(
        decoding_method="greedy",
        temperature=config.temperature,
        max_new_tokens=max_tokens_override or config.max_tokens,
    )
    model = ModelInference(
        model_id=(config.model or PROVIDER_META["watsonx"]["default_model"]).strip(),
        project_id=config.project_id.strip(),
        credentials=credentials,
        params=parameters,
    )
    return str(model.generate_text(prompt))


# ---------------------------------------------------------------------------
# Smart Symptom-, Conversation-, Schedule-, & Feedback-Aware Local Demo Engine
# ---------------------------------------------------------------------------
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
    if any(w in lower for w in ("severe", "intense", "unbearable", "extreme", "terrible", "sharp", "debilitating", "8/10", "9/10", "10/10")):
        return "severe"
    if any(w in lower for w in ("moderate", "persistent", "throbbing", "worsening", "constant", "aching", "burning", "5/10", "6/10", "7/10")):
        return "moderate"
    return "mild"


def _detect_theme(text: str) -> str:
    lower = text.lower()
    if any(w in lower for w in ("throat", "cough", "congestion", "runny nose", "sinus", "fever", "chills", "cold", "flu")):
        return "respiratory"
    if any(w in lower for w in ("headache", "migraine", "eye strain", "screen", "temple", "dizzy")):
        return "headache"
    if any(w in lower for w in ("sleep", "insomnia", "tired", "fatigue", "exhausted", "groggy", "awake", "drowsy")):
        return "sleep_fatigue"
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


def _mock_intake_followup(prompt: str) -> str:
    """Generate a warm conversational follow-up question + quick reply chips for the intake chat."""
    match = re.search(r"CONVERSATION:\s*(.*?)\nTASK:", prompt, re.DOTALL)
    convo = match.group(1).strip() if match else prompt
    theme = _detect_theme(convo)
    lower = convo.lower()

    turn_match = re.search(r"TURN_NUMBER:\s*(\d+)", prompt)
    turn_num = int(turn_match.group(1)) if turn_match else 1

    has_duration = _extract_duration(convo) != "Not explicitly stated (estimated 1-3 days)"
    has_severity = any(
        w in lower
        for w in ("mild", "moderate", "severe", "intense", "throbbing", "slight", "/10", "manageable")
    )

    if turn_num >= 2:
        return json.dumps(
            {
                "ready_for_triage": True,
                "assistant_message": (
                    "Thanks for sharing those details! I have a clear picture of what you're experiencing "
                    "and I'm ready to build your personalized triage overview, daily health plan, and schedule."
                ),
                "quick_replies": [],
            },
            indent=2,
        )

    questions_by_theme = {
        "respiratory": (
            "Got it — to narrow this down safely, do you have a fever or body aches, "
            "and does it feel mild, moderate, or worsening?",
            [
                "Mild, no fever — just congestion & fatigue",
                "Moderate with a low-grade fever and body aches",
                "Worse in the morning, no fever",
            ],
        ),
        "headache": (
            "Thanks for sharing. Is the headache throbbing or dull, and are you noticing "
            "any light sensitivity, dehydration, or long screen hours?",
            [
                "Dull & mild after 8+ hours on screens",
                "Moderate throbbing with light sensitivity",
                "Mild, comes with neck/shoulder tightness",
            ],
        ),
        "sleep_fatigue": (
            "That sounds draining. Roughly how many hours of sleep are you averaging right now, "
            "and do you take caffeine or use screens late in the evening?",
            [
                "About 5–6 hours; late phone scrolling & afternoon coffee",
                "7 hours but wake up feeling unrefreshed",
                "Trouble falling asleep due to racing thoughts",
            ],
        ),
        "digestive": (
            "Thanks for letting me know. Did this start after a specific meal, "
            "and are you able to keep water down comfortably?",
            [
                "Mild bloating after heavy meals; drinking water fine",
                "Moderate nausea since last night, sipping fluids",
                "Acid/heartburn mainly in the evening",
            ],
        ),
        "stress": (
            "I hear you. Is the stress showing up physically (like tight shoulders, poor sleep, or headaches), "
            "and how intense does it feel day to day?",
            [
                "Moderate — tight shoulders and trouble unwinding at night",
                "Mild afternoon overwhelm during work",
                "Persistent mental fatigue for the past week",
            ],
        ),
        "musculoskeletal": (
            "Got it. Did the stiffness start after sitting/desk work or physical strain, "
            "and how intense is the discomfort right now?",
            [
                "Mild stiffness from long desk sessions",
                "Moderate soreness after exercise yesterday",
                "Dull ache that eases with gentle movement",
            ],
        ),
        "general": (
            "To tailor your plan accurately: how long have you noticed these symptoms, "
            "and would you rate them as mild, moderate, or severe?",
            [
                "Started 2–3 days ago, mostly mild",
                "About a week, moderate and persistent",
                "Just started today, mild discomfort",
            ],
        ),
    }

    q_text, chips = questions_by_theme[theme]
    if not has_duration and theme != "general":
        q_text = f"How long has this been going on? Also, {q_text[0].lower()}{q_text[1:]}"
    elif not has_severity and "mild" not in q_text.lower():
        q_text += " Would you describe it as mild or moderate?"

    return json.dumps(
        {
            "ready_for_triage": False,
            "assistant_message": q_text,
            "quick_replies": chips,
        },
        indent=2,
    )


def _mock_intake(prompt: str) -> str:
    match = re.search(r'A user says: "(.*?)"', prompt, re.DOTALL)
    raw_text = match.group(1).strip() if match else ""

    # Pull out follow-up context if present
    clean_for_split = re.sub(r"Follow-up details:\s*", ", ", raw_text, flags=re.IGNORECASE)
    parts = [
        p.strip(" .")
        for p in re.split(r"[,;\n]+|\band\b|\bwith\b", clean_for_split)
        if p.strip(" .") and len(p.strip(" .")) > 2
    ]
    symptoms = parts[:5] if parts else ["mild fatigue", "general discomfort"]
    theme = _detect_theme(raw_text)

    follow_ups = {
        "respiratory": [
            "Monitor your temperature morning and evening for any spike above 100.4°F (38°C).",
            "Note whether mucus or cough worsens after 5–7 days.",
        ],
        "sleep_fatigue": [
            "Track your bedtime, wake time, and last caffeine intake for 3 days.",
            "Note whether daytime energy improves after 15 minutes of morning sunlight.",
        ],
        "headache": [
            "Log daily water intake and screen stretches between breaks.",
            "Note whether light, sound, or posture triggers flare-ups.",
        ],
        "digestive": [
            "Keep a brief 2-day food and symptom log to spot trigger meals.",
            "Watch for steady hydration and gradual return of appetite.",
        ],
        "stress": [
            "Notice which time of day tension peaks so breaks can be timed ahead of it.",
            "Track how evening wind-down affects next-day calm.",
        ],
        "musculoskeletal": [
            "Check monitor height and chair support during work hours.",
            "Note whether gentle mobility relieves tightness after 10 minutes.",
        ],
        "general": [
            "Track whether symptoms trend better, steady, or worse over the next 48 hours.",
            "Keep a note of any medications or supplements you're taking.",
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

    # Closed-loop personalization: adapt based on past user feedback if present
    prefer_indoor = any(k in lower for k in ("indoor", "inside", "stretch instead", "at home", "no outdoor"))
    prefer_short = any(k in lower for k in ("shorter", "short", "10 min", "busy", "less time"))

    if prefer_indoor:
        exercise_item = "Exercise: 12-minute indoor mobility & gentle stretching routine (adapted from your past feedback)"
    elif prefer_short or "light" in lower:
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

    extra_items = []
    notes_match = re.search(r"Dietary/health notes:\s*([^\n;]+)", summary_section)
    if notes_match:
        note = notes_match.group(1).strip()
        if note:
            extra_items.append(
                f"Personalization: Keep your noted context in mind ({note}) when selecting meals and pacing"
            )

    if "past user feedback" in lower and not prefer_indoor:
        extra_items.append(
            "Continuity: Adjusted pacing and reminders based on your previous check-in feedback"
        )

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

    prefer_indoor = "indoor" in prompt.lower()
    movement_block = (
        "12-minute indoor gentle mobility & stretching session"
        if prefer_indoor
        else "Gentle outdoor walk and light stretching session"
    )

    schedule = [
        f"{_format_clock(wake_dt + timedelta(minutes=15))} - Hydrate with a full glass of water and get 10 minutes of natural light",
        f"{at_fraction(0.08)} - Balanced, nourishing breakfast aligned with your health plan",
        f"{at_fraction(0.24)} - Mid-morning hydration, posture reset, and 5-minute breathing pause",
        f"{at_fraction(0.42)} - Nutrient-dense lunch with vegetables and steady hydration",
        f"{at_fraction(0.60)} - {movement_block}",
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
        f'Your feedback ("{feedback}") has been saved and will automatically guide future health plans. '
        if feedback
        else ""
    )
    history_note = (
        f"Across your {hist_count} logged session(s), "
        if hist_count > 0
        else "For your first session, "
    )

    return json.dumps(
        {
            "reflection": (
                f"{feedback_note}{history_note}HealthMate AI will carry forward these adaptations: "
                "(1) tailoring activity style and intensity to your stated preferences, "
                "(2) refining follow-up questions around recurring symptoms, and "
                "(3) keeping your schedule aligned with your daily energy rhythm."
            )
        },
        indent=2,
    )


def _mock_generate(prompt: str) -> str:
    if "CONVERSATION:" in prompt and "ready_for_triage" in prompt:
        return _mock_intake_followup(prompt)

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


def generate_text(prompt: str, config: LLMConfig | None = None) -> str:
    """Generate text via the configured LLM provider, with optional safe fallback to Demo Mode."""
    global _last_fallback_notice
    cfg = config or _active_config

    if is_demo_mode(cfg):
        return _mock_generate(prompt)

    try:
        if cfg.provider == "gemini":
            return _call_gemini(prompt, cfg)
        if cfg.provider == "openai":
            return _call_openai(prompt, cfg)
        if cfg.provider == "ollama":
            return _call_ollama(prompt, cfg)
        if cfg.provider == "watsonx":
            return _call_watsonx(prompt, cfg)
        return _mock_generate(prompt)
    except Exception as exc:
        if cfg.fallback_to_demo:
            _last_fallback_notice = (
                f"{cfg.display_name} failed ({exc}). Fell back to Local Demo Mode for this run."
            )
            return _mock_generate(prompt)
        raise ProviderError(str(exc)) from exc
