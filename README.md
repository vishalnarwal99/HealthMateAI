# 🩺 HealthMate AI

An AI-powered multi-agent wellness triage and daily health planning assistant built with **Streamlit** and **IBM watsonx.ai** (with an automatic **Local Demo Mode** fallback when credentials aren't configured).

> ⚠️ **Medical Disclaimer:** HealthMate AI is for educational and wellness purposes only. It does not provide medical diagnoses or replace advice from a qualified healthcare professional.

---

## Features

- **5-Agent Wellness Pipeline** with live step-by-step progress:
  1. **Intake Agent** (`agents/intake_agent.py`) — structures symptoms, duration, severity, and follow-up questions.
  2. **Triage Agent** (`agents/diagnosis_agent.py`) — surfaces top informational possibilities and next steps.
  3. **Behavior Coach** (`agents/behavior_coach_agent.py`) — builds an interactive daily habit checklist (diet, exercise, sleep, stress reduction).
  4. **Planner Agent** (`agents/planner_agent.py`) — maps habits into a timed schedule aligned to your wake/sleep hours.
  5. **Reflector Agent** (`agents/reflector_agent.py`) — reviews your feedback alongside recent history to suggest improvements.
- **Emergency Red-Flag Safety Layer** (`utils/safety.py`) — screens for urgent warning signs (e.g., chest pain, breathing difficulty, stroke signs, severe allergic reactions) and displays an immediate emergency alert before showing routine wellness advice.
- **Personal Context Sidebar** — customize wake time, bedtime, activity level, age group, and dietary/health notes.
- **Interactive Dashboard & Exports** — severity badges, checkable daily habits with live progress tracking, visual schedule timeline, `.ics` calendar download, Markdown report export, and persistent session history.
- **Zero-Config Local Demo Mode** — runs out of the box without IBM watsonx.ai credentials; seamlessly upgrades to live `ibm/granite-3-8b-instruct` inference once `.env` credentials are configured.

---

## Quick Start

### 1. Install dependencies
```bash
pip install -r requirements.txt
```
*(For Local Demo Mode only, `streamlit` and `python-dotenv` are sufficient.)*

### 2. (Optional) Configure IBM watsonx.ai
Copy `.env.example` to `.env` and fill in your IBM Cloud / watsonx.ai details:
```bash
cp .env.example .env
```

### 3. Run the web app
```bash
streamlit run app.py
```
Then open **http://localhost:8501** in your browser.

### Optional CLI Mode
```bash
python main.py
```

---

## Project Structure

```text
HealthMateAI/
├── app.py                     # Streamlit v2 dashboard UI
├── main.py                    # CLI pipeline runner
├── agents/
│   ├── intake_agent.py        # Symptom structuring
│   ├── diagnosis_agent.py     # Possible conditions & next steps
│   ├── behavior_coach_agent.py# Daily health checklist
│   ├── planner_agent.py       # Timed daily schedule
│   └── reflector_agent.py     # Feedback & session reflection
├── utils/
│   ├── watsonx_client.py      # IBM watsonx.ai client + local demo engine
│   ├── safety.py              # Emergency red-flag detector
│   ├── json_parser.py         # Tolerant LLM JSON extraction
│   ├── logger.py              # Atomic session history storage
│   └── exporters.py           # .ics calendar & Markdown report builders
└── data/
    └── user_logs.json         # Local session log store
```
