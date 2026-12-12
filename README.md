# 🩺 HealthMate AI

An AI-powered multi-agent wellness triage, habit coaching, and daily scheduling assistant built with **Streamlit** and a **pluggable multi-provider LLM engine** (**Local Demo Mode**, **Google Gemini**, **OpenAI / Compatible**, **Local Ollama**, and **IBM watsonx.ai**).

> ⚠️ **Medical Disclaimer:** HealthMate AI is for educational and wellness purposes only. It does not provide medical diagnoses or replace advice from a qualified healthcare professional.

---

## Key Features

- **Conversational Guided Intake Chat** (plus **Instant One-Shot Mode**) — HealthMate AI asks targeted clarifying follow-up questions with clickable quick-reply chips before generating your wellness plan (or lets you skip straight to results with one click).
- **Multi-Provider AI Hub** (`utils/llm_provider.py`) — Switch seamlessly in the sidebar or via `.env`:
  - **Local Demo Mode** — zero-config, symptom-, schedule-, and feedback-aware local engine.
  - **Google Gemini** (`gemini-2.5-flash`, etc.) — REST integration, zero extra SDK required.
  - **OpenAI / Compatible** (`gpt-4o-mini`, or custom `OPENAI_BASE_URL` for Groq, Together, LM Studio).
  - **Local Ollama** (`llama3.2`, `gemma3`, etc.) — auto-detects installed local models for 100% private inference.
  - **IBM watsonx.ai** (`ibm/granite-3-8b-instruct`) — preserves original IBM Granite support.
  - Includes a **Test Connection** button and safe fallback to Demo Mode if an endpoint is unreachable.
- **Emergency Red-Flag Safety Layer** (`utils/safety.py`) — Runs continuously on every check-in message and follow-up reply, with negation awareness (e.g., *"no chest pain"*), pausing routine wellness plans and surfacing an urgent medical alert when warning signs appear.
- **Closed-Loop Feedback Memory** — Feedback you leave in the **Feedback & Reflection** tab is automatically fed back into future Behavior Coach and Planner runs (for example, switching outdoor walks to indoor mobility stretches if you ask for it).
- **5-Tab Modern Dashboard & Exports** — Severity pills, symptom chips, interactive daily checklist with completion progress, visual wake/bedtime-aligned timeline, **`.ics` Calendar** & **Markdown Report** exports, sidebar **Session History**, and an **Insights & Trends** analytics tab.

---

## Quick Start

### 1. Install dependencies
```bash
pip install streamlit python-dotenv requests
```
*(To use IBM watsonx.ai, also install `pip install -r requirements.txt`.)*

### 2. (Optional) Configure an AI provider
Copy `.env.example` to `.env` and fill in your preferred provider credentials—or enter them directly in the sidebar **AI Provider Settings** panel (or leave blank for Local Demo Mode):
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
├── app.py                     # Streamlit v3 dashboard (Guided Chat, Provider Hub, Insights)
├── main.py                    # CLI pipeline runner
├── agents/
│   ├── intake_agent.py        # Conversational follow-ups & symptom structuring
│   ├── diagnosis_agent.py     # Possible conditions & next steps
│   ├── behavior_coach_agent.py# Personalized daily health checklist (with feedback memory)
│   ├── planner_agent.py       # Wake/bedtime-aligned daily schedule
│   └── reflector_agent.py     # Feedback review & continuous improvement
├── utils/
│   ├── llm_provider.py        # Multi-provider engine (Demo, Gemini, OpenAI, Ollama, watsonx)
│   ├── watsonx_client.py      # Backwards-compatible facade for generate()
│   ├── safety.py              # Emergency red-flag detector with negation awareness
│   ├── json_parser.py         # Tolerant LLM JSON extraction
│   ├── logger.py              # Atomic session history storage (upsert/load/clear)
│   ├── exporters.py           # RFC 5545 .ics calendar & Markdown report builders
│   └── insights.py            # Symptom frequency & severity trend analytics
└── data/
    └── user_logs.json         # Local session log store
```
