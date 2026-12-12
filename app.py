import html
import os
import uuid
from datetime import date, datetime, time, timezone
from typing import Any

import streamlit as st

from agents.behavior_coach_agent import run_behavior_coach
from agents.diagnosis_agent import run_diagnosis
from agents.intake_agent import run_intake_followup, run_symptoms_intake
from agents.planner_agent import run_planner_agent
from agents.reflector_agent import run_reflector
from utils.exporters import build_ics_calendar, build_markdown_report, parse_schedule_item
from utils.insights import compute_wellness_insights
from utils.json_parser import parse_agent_json
from utils.llm_provider import (
    LLMConfig,
    PROVIDER_META,
    detect_default_config,
    get_runtime_mode,
    is_demo_mode,
    list_ollama_models,
    pop_fallback_notice,
    set_active_config,
    test_connection,
)
from utils.logger import clear_logs, load_logs, upsert_log
from utils.safety import detect_red_flags

st.set_page_config(
    page_title="HealthMate AI",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
    .block-container {
        padding-top: 1.6rem;
        padding-bottom: 2.5rem;
        max-width: 1160px;
    }
    .hm-hero {
        padding: 1.35rem 1.6rem;
        border-radius: 16px;
        background: linear-gradient(135deg, rgba(13, 148, 136, 0.16), rgba(14, 165, 233, 0.09));
        border: 1px solid rgba(13, 148, 136, 0.30);
        margin-bottom: 1.15rem;
    }
    .hm-hero-top {
        display: flex;
        align-items: center;
        justify-content: space-between;
        flex-wrap: wrap;
        gap: 0.75rem;
    }
    .hm-title {
        font-size: 1.9rem;
        font-weight: 700;
        margin: 0;
        letter-spacing: -0.02em;
    }
    .hm-subtitle {
        margin: 0.35rem 0 0 0;
        opacity: 0.85;
        font-size: 0.96rem;
    }
    .hm-pills-row {
        display: flex;
        align-items: center;
        flex-wrap: wrap;
        gap: 0.45rem;
    }
    .hm-mode-pill {
        display: inline-flex;
        align-items: center;
        gap: 0.45rem;
        padding: 0.32rem 0.78rem;
        border-radius: 999px;
        font-size: 0.8rem;
        font-weight: 600;
        border: 1px solid rgba(13, 148, 136, 0.38);
        background: rgba(13, 148, 136, 0.14);
    }
    .hm-memory-pill {
        display: inline-flex;
        align-items: center;
        gap: 0.35rem;
        padding: 0.32rem 0.75rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
        border: 1px solid rgba(168, 85, 247, 0.36);
        background: rgba(168, 85, 247, 0.12);
    }
    .hm-mode-dot {
        width: 8px;
        height: 8px;
        border-radius: 50%;
        background: #10b981;
        display: inline-block;
    }
    .hm-mode-dot.demo {
        background: #f59e0b;
    }
    .hm-badge {
        display: inline-block;
        padding: 0.24rem 0.68rem;
        border-radius: 999px;
        font-size: 0.8rem;
        font-weight: 600;
        letter-spacing: 0.01em;
    }
    .hm-sev-mild {
        background: rgba(16, 185, 129, 0.16);
        color: #10b981;
        border: 1px solid rgba(16, 185, 129, 0.35);
    }
    .hm-sev-moderate {
        background: rgba(245, 158, 11, 0.16);
        color: #f59e0b;
        border: 1px solid rgba(245, 158, 11, 0.35);
    }
    .hm-sev-severe {
        background: rgba(239, 68, 68, 0.18);
        color: #ef4444;
        border: 1px solid rgba(239, 68, 68, 0.4);
    }
    .hm-chip-wrap {
        display: flex;
        flex-wrap: wrap;
        gap: 0.45rem;
        margin: 0.4rem 0 0.9rem 0;
    }
    .hm-chip {
        padding: 0.3rem 0.72rem;
        border-radius: 999px;
        font-size: 0.86rem;
        background: rgba(14, 165, 233, 0.12);
        border: 1px solid rgba(14, 165, 233, 0.28);
    }
    .hm-card {
        padding: 1rem 1.15rem;
        border-radius: 12px;
        background: rgba(128, 128, 128, 0.06);
        border: 1px solid rgba(128, 128, 128, 0.2);
        margin-bottom: 0.7rem;
        line-height: 1.5;
    }
    .hm-condition-card {
        padding: 0.85rem 1.1rem;
        border-radius: 12px;
        background: rgba(13, 148, 136, 0.07);
        border: 1px solid rgba(13, 148, 136, 0.22);
        border-left: 4px solid #0d9488;
        margin-bottom: 0.6rem;
        font-weight: 500;
    }
    .hm-timeline-item {
        display: flex;
        align-items: flex-start;
        gap: 0.9rem;
        padding: 0.75rem 1rem;
        border-radius: 12px;
        background: rgba(128, 128, 128, 0.06);
        border: 1px solid rgba(128, 128, 128, 0.18);
        border-left: 4px solid #0ea5e9;
        margin-bottom: 0.55rem;
    }
    .hm-timeline-time {
        min-width: 84px;
        font-weight: 700;
        font-size: 0.86rem;
        color: #0ea5e9;
        padding-top: 0.08rem;
    }
    .hm-timeline-body {
        font-size: 0.95rem;
        line-height: 1.45;
    }
    .hm-redflag {
        padding: 1.15rem 1.3rem;
        border-radius: 14px;
        background: rgba(239, 68, 68, 0.12);
        border: 1px solid rgba(239, 68, 68, 0.48);
        border-left: 6px solid #ef4444;
        margin: 0.9rem 0 1.2rem 0;
    }
    .hm-redflag h4 {
        margin: 0 0 0.45rem 0;
        color: #ef4444;
    }
    .hm-footer {
        margin-top: 2rem;
        padding-top: 0.9rem;
        border-top: 1px solid rgba(128, 128, 128, 0.2);
        font-size: 0.84rem;
        opacity: 0.78;
    }
</style>
"""

st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

SAMPLE_PROMPTS = [
    (
        "🤕 Headache & Eye Strain",
        "I have had a dull headache behind my eyes and neck stiffness for 2 days after long screen sessions.",
    ),
    (
        "😴 Fatigue & Poor Sleep",
        "I feel exhausted every afternoon and have had trouble falling asleep for the past week.",
    ),
    (
        "🤧 Sore Throat & Cold",
        "Mild sore throat, nasal congestion, and occasional dry cough since yesterday morning.",
    ),
    (
        "🚨 Red-Flag Safety Test",
        "Sudden chest pain and shortness of breath that started 20 minutes ago.",
    ),
]

PROVIDER_KEYS = list(PROVIDER_META.keys())


def _init_state() -> None:
    default_cfg = detect_default_config()
    defaults: dict[str, Any] = {
        "symptom_input": "",
        "active_session": None,
        "red_flags": [],
        "red_flag_input": "",
        "red_flag_override": False,
        "intake_mode": "💬 Guided Intake Chat",
        "chat_messages": [],
        "chat_quick_replies": [],
        "chat_completed": False,
        "fallback_notice": "",
        "conn_test_result": None,
        "ollama_models": [],
        "selected_provider": default_cfg.provider,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def _reset_chat() -> None:
    st.session_state.chat_messages = []
    st.session_state.chat_quick_replies = []
    st.session_state.chat_completed = False


def _start_new_checkin() -> None:
    st.session_state.symptom_input = ""
    st.session_state.active_session = None
    st.session_state.red_flags = []
    st.session_state.red_flag_input = ""
    st.session_state.red_flag_override = False
    st.session_state.fallback_notice = ""
    _reset_chat()


def _load_history_session(record: dict[str, Any]) -> None:
    st.session_state.active_session = record
    st.session_state.symptom_input = record.get("user_input", "")
    st.session_state.red_flags = []
    st.session_state.red_flag_override = False
    st.session_state.fallback_notice = ""
    _reset_chat()


def _set_instant_example(prompt_text: str) -> None:
    st.session_state.symptom_input = prompt_text
    st.session_state.red_flags = []
    st.session_state.red_flag_override = False


def _format_short_timestamp(ts: str | None) -> str:
    if not ts:
        return "Saved session"
    try:
        dt = datetime.fromisoformat(ts.replace("Z", "+00:00"))
        return dt.astimezone().strftime("%b %d, %I:%M %p")
    except ValueError:
        return str(ts)[:16]


def _severity_badge_html(severity: str) -> str:
    sev = (severity or "mild").strip().lower()
    if "severe" in sev:
        css_cls, label = "hm-sev-severe", "Severe"
    elif "moderate" in sev:
        css_cls, label = "hm-sev-moderate", "Moderate"
    else:
        css_cls, label = "hm-sev-mild", "Mild"
    return f'<span class="hm-badge {css_cls}">{label}</span>'


def _split_plan_item(item: str) -> tuple[str, str]:
    text = str(item).strip()
    if ":" in text:
        prefix, rest = text.split(":", 1)
        if 2 <= len(prefix.strip()) <= 24:
            return prefix.strip(), rest.strip()
    return "Habit", text


def _combine_chat_as_symptom_text(messages: list[dict[str, str]]) -> str:
    user_msgs = [m["content"].strip() for m in messages if m.get("role") == "user" and m.get("content", "").strip()]
    if not user_msgs:
        return ""
    if len(user_msgs) == 1:
        return user_msgs[0]
    return f"{user_msgs[0]} Follow-up details: {'; '.join(user_msgs[1:])}"


def _run_pipeline(
    user_input: str,
    profile: dict[str, Any],
    intake_chat: list[dict[str, str]] | None = None,
) -> dict[str, Any]:
    with st.status("Running HealthMate AI multi-agent pipeline...", expanded=True) as status:
        st.write("1/4 🩺 **Intake Agent** — structuring your symptoms and duration...")
        symptoms_raw = run_symptoms_intake(user_input, profile=profile)

        st.write("2/4 📋 **Triage Agent** — evaluating possible conditions & next steps...")
        diagnosis_raw = run_diagnosis(symptoms_raw, profile=profile)

        st.write("3/4 🧘 **Behavior Coach** — personalizing your daily health plan (with past feedback memory)...")
        plan_raw = run_behavior_coach(diagnosis_raw, profile=profile)

        st.write("4/4 🗓️ **Planner Agent** — building your timed schedule...")
        schedule_raw = run_planner_agent(plan_raw, profile=profile)

        status.update(label="✅ Personalized health plan ready!", state="complete", expanded=False)

    notice = pop_fallback_notice()
    if notice:
        st.session_state.fallback_notice = notice

    session_record = {
        "id": uuid.uuid4().hex[:8],
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "user_input": user_input,
        "provider": get_runtime_mode(),
        "profile": profile,
        "intake_chat": intake_chat or [],
        "symptoms": symptoms_raw,
        "diagnosis": diagnosis_raw,
        "plan": plan_raw,
        "schedule": schedule_raw,
        "feedback": "",
        "feedback_rating": "",
        "reflection": None,
    }
    return upsert_log(session_record)


def _handle_chat_user_message(text: str, profile: dict[str, Any]) -> None:
    cleaned = text.strip()
    if not cleaned:
        return

    st.session_state.chat_messages.append({"role": "user", "content": cleaned})
    combined_so_far = _combine_chat_as_symptom_text(st.session_state.chat_messages)

    flags = detect_red_flags(combined_so_far)
    if flags:
        st.session_state.red_flags = flags
        st.session_state.red_flag_input = combined_so_far
        st.session_state.red_flag_override = False
        st.session_state.active_session = None
        st.session_state.chat_quick_replies = []
        return

    st.session_state.red_flags = []
    with st.spinner("HealthMate AI is reviewing your response..."):
        followup_raw = run_intake_followup(st.session_state.chat_messages, profile=profile)

    notice = pop_fallback_notice()
    if notice:
        st.session_state.fallback_notice = notice

    parsed = parse_agent_json(
        followup_raw,
        default={
            "ready_for_triage": True,
            "assistant_message": "Thanks! Generating your wellness plan now.",
            "quick_replies": [],
        },
    )
    reply_msg = str(parsed.get("assistant_message") or "Thanks for sharing!").strip()
    ready = bool(parsed.get("ready_for_triage", False))
    quick_replies = [str(q).strip() for q in (parsed.get("quick_replies") or []) if str(q).strip()][:3]

    st.session_state.chat_messages.append({"role": "assistant", "content": reply_msg})
    st.session_state.chat_quick_replies = [] if ready else quick_replies

    if ready:
        st.session_state.chat_completed = True
        st.session_state.active_session = _run_pipeline(
            combined_so_far,
            profile=profile,
            intake_chat=list(st.session_state.chat_messages),
        )


_init_state()

# ---------------------------------------------------------------------------
# Sidebar: AI Provider Hub, Personal Preferences & Session History
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### 🩺 HealthMate AI")

    if st.button("➕ New Check-In", use_container_width=True, type="primary"):
        _start_new_checkin()
        st.rerun()

    st.divider()
    with st.expander("🤖 AI Provider Settings", expanded=False):
        provider_id = st.selectbox(
            "Backend Provider",
            options=PROVIDER_KEYS,
            format_func=lambda k: PROVIDER_META[k]["label"],
            key="selected_provider",
        )
        st.caption(PROVIDER_META[provider_id]["description"])

        api_key = ""
        base_url = ""
        project_id = ""
        model_name = PROVIDER_META[provider_id]["default_model"]

        if provider_id == "gemini":
            api_key = st.text_input(
                "Gemini API Key",
                value=os.getenv("GEMINI_API_KEY", ""),
                type="password",
                placeholder="AIza...",
                help="Stored only in this session (or loaded from GEMINI_API_KEY in .env).",
            )
            model_name = st.text_input(
                "Model",
                value=os.getenv("GEMINI_MODEL", PROVIDER_META["gemini"]["default_model"]),
            )
        elif provider_id == "openai":
            api_key = st.text_input(
                "OpenAI API Key",
                value=os.getenv("OPENAI_API_KEY", ""),
                type="password",
                placeholder="sk-...",
            )
            base_url = st.text_input(
                "Base URL (OpenAI or compatible)",
                value=os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1"),
            )
            model_name = st.text_input(
                "Model",
                value=os.getenv("OPENAI_MODEL", PROVIDER_META["openai"]["default_model"]),
            )
        elif provider_id == "ollama":
            base_url = st.text_input(
                "Ollama URL",
                value=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
            )
            if st.button("🔍 Detect Local Models", use_container_width=True):
                st.session_state.ollama_models = list_ollama_models(base_url)
                if not st.session_state.ollama_models:
                    st.warning("No local Ollama models detected at that URL.")
            if st.session_state.ollama_models:
                model_name = st.selectbox("Local Model", options=st.session_state.ollama_models)
            else:
                model_name = st.text_input(
                    "Model Name",
                    value=os.getenv("OLLAMA_MODEL", PROVIDER_META["ollama"]["default_model"]),
                )
        elif provider_id == "watsonx":
            api_key = st.text_input(
                "IBM Cloud API Key",
                value=os.getenv("API_KEY", ""),
                type="password",
            )
            project_id = st.text_input(
                "Project ID",
                value=os.getenv("PROJECT_ID", ""),
            )
            base_url = st.text_input(
                "Endpoint URL",
                value=os.getenv("URL", "https://us-south.ml.cloud.ibm.com"),
            )
            model_name = st.text_input(
                "Model ID",
                value=os.getenv("WATSONX_MODEL", PROVIDER_META["watsonx"]["default_model"]),
            )

        fallback_enabled = st.checkbox(
            "Fallback to Demo Mode if API fails",
            value=True,
            help="Keeps the app responsive if a key is missing or an endpoint is offline.",
        )

        llm_cfg = LLMConfig(
            provider=provider_id,
            model=model_name.strip() or PROVIDER_META[provider_id]["default_model"],
            api_key=api_key,
            base_url=base_url,
            project_id=project_id,
            fallback_to_demo=fallback_enabled,
        )
        set_active_config(llm_cfg)

        if st.button("🔌 Test Connection", use_container_width=True):
            ok, msg = test_connection(llm_cfg)
            st.session_state.conn_test_result = (ok, msg)

        if st.session_state.conn_test_result:
            ok, msg = st.session_state.conn_test_result
            if ok:
                st.success(msg)
            else:
                st.error(msg)

    mode_label = get_runtime_mode()
    if is_demo_mode():
        st.caption("🧪 Active: **Local Demo Mode** (switch provider above anytime)")
    else:
        st.caption(f"🟢 Active: **{mode_label}**")

    st.divider()
    st.markdown("#### ⚙️ Personal Preferences")
    st.caption("Tailors your health plan and timed schedule.")

    age_group = st.selectbox(
        "Age Group (optional)",
        options=["Prefer not to say", "18–29", "30–44", "45–59", "60+"],
        index=0,
    )
    activity_level = st.selectbox(
        "Current Activity Level",
        options=["Light", "Moderate", "Active"],
        index=1,
    )
    col_w, col_b = st.columns(2)
    with col_w:
        wake_time = st.time_input("Wake Time", value=time(7, 30))
    with col_b:
        bed_time = st.time_input("Bedtime", value=time(22, 30))

    health_notes = st.text_input(
        "Dietary or Health Context",
        placeholder="e.g., Vegetarian, desk job, caffeine-sensitive",
    )

    profile_context = {
        "age_group": "" if age_group == "Prefer not to say" else age_group,
        "activity_level": activity_level,
        "wake_time": wake_time.strftime("%H:%M"),
        "bed_time": bed_time.strftime("%H:%M"),
        "health_notes": health_notes.strip(),
    }

    st.divider()
    logs = load_logs()
    insights_summary = compute_wellness_insights(logs)
    st.markdown(f"#### 🗂️ Session History ({len(logs)})")

    if insights_summary["feedback_count"] > 0:
        st.caption(
            f"🧠 Closed-loop memory active ({insights_summary['feedback_count']} past feedback note(s) guiding new plans)"
        )

    if not logs:
        st.caption("Completed check-ins will appear here.")
    else:
        for idx, rec in enumerate(reversed(logs[-10:])):
            preview = (rec.get("user_input") or "Untitled session").strip().replace("\n", " ")
            if len(preview) > 38:
                preview = preview[:35] + "..."
            label = f"{_format_short_timestamp(rec.get('timestamp'))}\n{preview}"
            rec_id = rec.get("id") or f"legacy_{idx}"
            if st.button(label, key=f"hist_{rec_id}_{idx}", use_container_width=True):
                _load_history_session(rec)
                st.rerun()

        with st.expander("Manage History"):
            if st.button("🗑️ Clear All History", use_container_width=True):
                clear_logs()
                _start_new_checkin()
                st.rerun()

# ---------------------------------------------------------------------------
# Hero Header
# ---------------------------------------------------------------------------
dot_cls = "demo" if is_demo_mode() else ""
memory_pill_html = (
    f'<div class="hm-memory-pill">🧠 Memory: {insights_summary["feedback_count"]} feedback note(s)</div>'
    if insights_summary["feedback_count"] > 0
    else ""
)
st.markdown(
    f"""
    <div class="hm-hero">
        <div class="hm-hero-top">
            <div>
                <h1 class="hm-title">🏥 HealthMate AI</h1>
                <p class="hm-subtitle">
                    Guided conversational triage, multi-provider AI, personalized wellness plans, and trend insights.
                </p>
            </div>
            <div class="hm-pills-row">
                {memory_pill_html}
                <div class="hm-mode-pill">
                    <span class="hm-mode-dot {dot_cls}"></span>
                    {html.escape(mode_label)}
                </div>
            </div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

if st.session_state.fallback_notice:
    st.warning(st.session_state.fallback_notice, icon="⚠️")

# ---------------------------------------------------------------------------
# Step 1: Check-In Mode (Guided Intake Chat vs Instant One-Shot)
# ---------------------------------------------------------------------------
intake_mode = st.radio(
    "Check-in experience:",
    options=["💬 Guided Intake Chat", "⚡ Instant One-Shot Check-In"],
    horizontal=True,
    key="intake_mode",
    label_visibility="collapsed",
)

if intake_mode == "💬 Guided Intake Chat":
    if not st.session_state.chat_messages:
        st.markdown("##### Start with a quick example or describe how you're feeling")
        sample_cols = st.columns(len(SAMPLE_PROMPTS))
        for col, (btn_label, prompt_text) in zip(sample_cols, SAMPLE_PROMPTS):
            with col:
                if st.button(btn_label, key=f"chat_sample_{btn_label}", use_container_width=True):
                    _handle_chat_user_message(prompt_text, profile_context)
                    st.rerun()

        with st.chat_message("assistant", avatar="🩺"):
            st.write(
                "Hi! I'm **HealthMate AI**. Tell me what symptoms you're experiencing—I'll ask one quick "
                "clarifying question to personalize your triage overview, daily health plan, and timed schedule."
            )
    else:
        for msg in st.session_state.chat_messages:
            avatar = "🧑" if msg["role"] == "user" else "🩺"
            with st.chat_message(msg["role"], avatar=avatar):
                st.write(msg["content"])

        # Clickable quick-reply chips when assistant is waiting for a follow-up answer
        if st.session_state.chat_quick_replies and not st.session_state.chat_completed:
            st.caption("Quick replies:")
            q_cols = st.columns(len(st.session_state.chat_quick_replies))
            for idx, (col, qr) in enumerate(zip(q_cols, st.session_state.chat_quick_replies)):
                with col:
                    if st.button(qr, key=f"qr_{len(st.session_state.chat_messages)}_{idx}", use_container_width=True):
                        _handle_chat_user_message(qr, profile_context)
                        st.rerun()

    # Inline chat input form (hidden once conversation finished and plan generated, with reset option)
    if not st.session_state.chat_completed and not st.session_state.red_flags:
        placeholder = (
            "Describe your symptoms (e.g., dull headache behind my eyes for 2 days)..."
            if not st.session_state.chat_messages
            else "Answer the follow-up question above..."
        )
        with st.form(key="guided_chat_form", clear_on_submit=True):
            c_in, c_btn = st.columns([5, 1.4])
            with c_in:
                chat_text = st.text_input(
                    "Message",
                    placeholder=placeholder,
                    label_visibility="collapsed",
                )
            with c_btn:
                send_clicked = st.form_submit_button("Send ➤", type="primary", use_container_width=True)

        if send_clicked:
            if not chat_text.strip():
                st.warning("Please enter a short description of your symptoms.")
            else:
                _handle_chat_user_message(chat_text, profile_context)
                st.rerun()

        if st.session_state.chat_messages:
            skip_col1, skip_col2 = st.columns([2.2, 4.8])
            with skip_col1:
                if st.button("⚡ Skip Follow-Up & Build Plan Now", use_container_width=True):
                    combined = _combine_chat_as_symptom_text(st.session_state.chat_messages)
                    st.session_state.chat_completed = True
                    st.session_state.chat_quick_replies = []
                    st.session_state.active_session = _run_pipeline(
                        combined,
                        profile=profile_context,
                        intake_chat=list(st.session_state.chat_messages),
                    )
                    st.rerun()
    elif st.session_state.chat_completed:
        if st.button("🔄 Start Another Guided Check-In"):
            _start_new_checkin()
            st.rerun()

else:
    # Instant One-Shot Mode
    st.markdown("##### Quick examples")
    sample_cols = st.columns(len(SAMPLE_PROMPTS))
    for col, (btn_label, prompt_text) in zip(sample_cols, SAMPLE_PROMPTS):
        with col:
            st.button(
                btn_label,
                key=f"instant_sample_{btn_label}",
                on_click=_set_instant_example,
                args=(prompt_text,),
                use_container_width=True,
            )

    user_input = st.text_area(
        "Describe your symptoms, how long they've lasted, and how intense they feel:",
        key="symptom_input",
        height=115,
        placeholder="Example: I've had a moderate headache and stiff neck for 2 days after working long hours at my computer...",
    )

    action_col1, _ = st.columns([2, 5])
    with action_col1:
        run_clicked = st.button("🚀 Analyze & Build Plan", type="primary", use_container_width=True)

    if run_clicked:
        if not user_input.strip():
            st.warning("Please describe your symptoms before running the analysis.")
        else:
            flags = detect_red_flags(user_input)
            st.session_state.red_flags = flags
            st.session_state.red_flag_input = user_input
            st.session_state.red_flag_override = False
            if flags:
                st.session_state.active_session = None
            else:
                st.session_state.active_session = _run_pipeline(user_input.strip(), profile_context)

# ---------------------------------------------------------------------------
# Emergency Red-Flag Callout (when triggered from either mode)
# ---------------------------------------------------------------------------
if st.session_state.red_flags:
    items_html = "".join(
        f"<li><strong>{html.escape(m.category)}</strong> "
        f"(detected: <em>\"{html.escape(m.matched_phrase)}\"</em>) — {html.escape(m.guidance)}</li>"
        for m in st.session_state.red_flags
    )
    st.markdown(
        f"""
        <div class="hm-redflag">
            <h4>🚨 Urgent Medical Warning Sign Detected</h4>
            <p>
                HealthMate AI paused routine wellness recommendations because your message mentions
                symptoms that may require <strong>immediate emergency medical care</strong>:
            </p>
            <ul>{items_html}</ul>
            <p style="margin-bottom:0;">
                <strong>What to do now:</strong> Call your local emergency number
                (e.g., <strong>911</strong>, <strong>999</strong>, or <strong>112</strong>)
                or go to the nearest emergency department right away. Do not rely on an AI wellness tool for urgent symptoms.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if not st.session_state.active_session:
        c_ov1, c_ov2 = st.columns([3.5, 2])
        with c_ov1:
            if st.button("I understand this is not medical care — preview general educational info anyway"):
                st.session_state.red_flag_override = True
                st.session_state.chat_completed = True
                st.session_state.active_session = _run_pipeline(
                    st.session_state.red_flag_input.strip(),
                    profile=profile_context,
                    intake_chat=list(st.session_state.chat_messages),
                )
                st.rerun()
        with c_ov2:
            if st.button("🔄 Clear & Start Over"):
                _start_new_checkin()
                st.rerun()

# ---------------------------------------------------------------------------
# Helper: Render Wellness Insights & Trends Panel
# ---------------------------------------------------------------------------
def _render_insights_panel(all_logs: list[dict[str, Any]]) -> None:
    stats = compute_wellness_insights(all_logs)
    st.markdown("#### 📊 Wellness Check-In Insights & Trends")
    if stats["total_sessions"] == 0:
        st.info("Complete at least one check-in to unlock symptom frequency, severity trends, and feedback memory insights.")
        return

    top_sym_label = stats["top_symptoms"][0]["symptom"] if stats["top_symptoms"] else "—"
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        st.metric("Total Check-Ins", stats["total_sessions"])
    with k2:
        st.metric("Feedback Notes", stats["feedback_count"])
    with k3:
        st.metric("AI Reflections", stats["reflections_count"])
    with k4:
        st.metric("Most Frequent Symptom", top_sym_label[:22])

    ch1, ch2 = st.columns(2, gap="large")
    with ch1:
        st.markdown("##### Severity Distribution")
        st.bar_chart(stats["severity_counts"], color="#0d9488", height=220)
    with ch2:
        st.markdown("##### Most Frequently Reported Symptoms")
        if stats["top_symptoms"]:
            sym_chart_data = {row["symptom"]: row["count"] for row in stats["top_symptoms"][:6]}
            st.bar_chart(sym_chart_data, color="#0ea5e9", height=220)
        else:
            st.caption("No recurring symptom tags yet.")

    if stats["recent_feedback"]:
        st.markdown("##### 🧠 Active Feedback Memory (Used in New Plans)")
        for item in stats["recent_feedback"]:
            badge = f" — <em>{html.escape(item['rating'])}</em>" if item["rating"] else ""
            ts_str = _format_short_timestamp(item["timestamp"])
            st.markdown(
                f"""
                <div class="hm-card">
                    <strong>{html.escape(ts_str)}</strong>{badge}<br/>
                    "{html.escape(item['feedback'])}"
                </div>
                """,
                unsafe_allow_html=True,
            )


# ---------------------------------------------------------------------------
# Step 2 & 3: 5-Tab Results & Insights Dashboard
# ---------------------------------------------------------------------------
session = st.session_state.active_session
if session:
    session_id = session.get("id", "current")
    symptoms_data = parse_agent_json(
        session.get("symptoms"),
        default={"symptoms": [], "duration": "Not specified", "severity": "mild"},
    )
    diagnosis_data = parse_agent_json(
        session.get("diagnosis"),
        default={"conditions": [], "advice": "No advice generated."},
    )
    plan_data = parse_agent_json(session.get("plan"), default={"daily_plan": []})
    schedule_data = parse_agent_json(session.get("schedule"), default={"schedule": []})
    reflection_data = (
        parse_agent_json(session.get("reflection"), default={})
        if session.get("reflection")
        else {}
    )

    plan_items: list[str] = plan_data.get("daily_plan") or []
    schedule_items: list[str] = schedule_data.get("schedule") or []
    symptom_list: list[str] = symptoms_data.get("symptoms") or []
    conditions: list[str] = diagnosis_data.get("conditions") or []

    # Top KPI summary strip
    st.markdown("---")
    m1, m2, m3, m4 = st.columns(4)
    with m1:
        st.caption("Estimated Severity")
        st.markdown(_severity_badge_html(str(symptoms_data.get("severity", "mild"))), unsafe_allow_html=True)
    with m2:
        st.metric("Duration", str(symptoms_data.get("duration", "Not specified"))[:26])
    with m3:
        st.metric("Plan Tasks", len(plan_items))
    with m4:
        st.metric("Scheduled Blocks", len(schedule_items))

    tab_overview, tab_plan, tab_schedule, tab_feedback, tab_insights = st.tabs(
        [
            "🩺 Triage & Overview",
            "✅ Daily Health Plan",
            "🗓️ Daily Schedule & Export",
            "💬 Feedback & Reflection",
            "📊 Insights & Trends",
        ]
    )

    # --- Tab 1: Triage & Overview ---
    with tab_overview:
        left_col, right_col = st.columns([1.05, 1.25], gap="large")

        with left_col:
            st.markdown("#### Identified Symptoms")
            if symptom_list:
                chips_html = "".join(
                    f'<span class="hm-chip">{html.escape(str(s))}</span>' for s in symptom_list
                )
                st.markdown(f'<div class="hm-chip-wrap">{chips_html}</div>', unsafe_allow_html=True)
            else:
                st.caption("No structured symptoms extracted.")

            st.markdown(
                f"""
                <div class="hm-card">
                    <strong>Reported Duration:</strong> {html.escape(str(symptoms_data.get("duration", "Not specified")))}<br/>
                    <strong>Severity Level:</strong> {_severity_badge_html(str(symptoms_data.get("severity", "mild")))}<br/>
                    <strong>Generated By:</strong> {html.escape(str(session.get("provider") or mode_label))}
                </div>
                """,
                unsafe_allow_html=True,
            )

            follow_ups = symptoms_data.get("follow_up_questions") or []
            if follow_ups:
                st.markdown("#### What to Monitor & Track")
                for q in follow_ups:
                    st.markdown(f"- {q}")

        with right_col:
            st.markdown("#### Possible Conditions")
            st.caption("Informational possibilities only — not a clinical diagnosis.")
            if conditions:
                for idx, cond in enumerate(conditions, start=1):
                    st.markdown(
                        f'<div class="hm-condition-card">{idx}. {html.escape(str(cond))}</div>',
                        unsafe_allow_html=True,
                    )
            else:
                st.info("No candidate conditions returned.")

            advice_text = diagnosis_data.get("advice")
            if advice_text:
                st.markdown("#### Recommended Next Steps")
                st.info(str(advice_text), icon="💡")

        if session.get("intake_chat"):
            with st.expander("💬 View Intake Conversation Transcript"):
                for msg in session["intake_chat"]:
                    role_label = "You" if msg.get("role") == "user" else "HealthMate AI"
                    st.markdown(f"**{role_label}:** {msg.get('content', '')}")

    # --- Tab 2: Interactive Daily Health Plan ---
    checked_indices: set[int] = set()
    with tab_plan:
        st.markdown("#### Your Daily Wellness Checklist")
        st.caption("Check off habits as you complete them today.")

        if not plan_items:
            st.info("No daily plan items generated for this session.")
        else:
            for idx, item in enumerate(plan_items):
                category, body = _split_plan_item(item)
                checked = st.checkbox(
                    f"**{category}:** {body}",
                    key=f"plan_chk_{session_id}_{idx}",
                )
                if checked:
                    checked_indices.add(idx)

            pct = len(checked_indices) / len(plan_items)
            st.progress(pct, text=f"{len(checked_indices)} of {len(plan_items)} habits completed ({int(pct * 100)}%)")
            if len(checked_indices) == len(plan_items):
                st.success("🎉 You completed every item on your daily health plan!")

    # --- Tab 3: Visual Daily Schedule & Export ---
    with tab_schedule:
        st.markdown("#### Daily Wellness Timeline")
        saved_profile = session.get("profile") or profile_context
        st.caption(
            f"Aligned to wake time **{saved_profile.get('wake_time', '07:30')}** "
            f"and bedtime **{saved_profile.get('bed_time', '22:30')}**."
        )

        if not schedule_items:
            st.info("No schedule items generated for this session.")
        else:
            for entry in schedule_items:
                t_label, desc = parse_schedule_item(entry)
                badge = html.escape(t_label) if t_label else "Anytime"
                st.markdown(
                    f"""
                    <div class="hm-timeline-item">
                        <div class="hm-timeline-time">{badge}</div>
                        <div class="hm-timeline-body">{html.escape(desc)}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

        st.markdown("##### Export Your Plan")
        exp_c1, exp_c2 = st.columns(2)
        with exp_c1:
            ics_content = build_ics_calendar(schedule_items, plan_date=date.today())
            st.download_button(
                label="📅 Download Calendar (.ics)",
                data=ics_content,
                file_name=f"healthmate-schedule-{date.today().isoformat()}.ics",
                mime="text/calendar",
                use_container_width=True,
                disabled=not bool(schedule_items),
            )
        with exp_c2:
            md_report = build_markdown_report(session, checked_tasks=checked_indices)
            st.download_button(
                label="📄 Download Markdown Report (.md)",
                data=md_report,
                file_name=f"healthmate-report-{date.today().isoformat()}.md",
                mime="text/markdown",
                use_container_width=True,
            )

    # --- Tab 4: Feedback & Reflector (single-run + closed-loop memory) ---
    with tab_feedback:
        st.markdown("#### Share Feedback to Personalize Future Plans")
        st.caption(
            "Tell the AI Reflector Agent what worked or what you'd change (e.g., 'I prefer indoor stretches instead of walking outside'). "
            "Future check-ins automatically carry your preferences forward!"
        )

        with st.form(key=f"feedback_form_{session_id}", clear_on_submit=False):
            rating_options = ["👍 Helpful", "🤔 Somewhat helpful", "🛠️ Needs improvement"]
            saved_rating = session.get("feedback_rating")
            default_rating_idx = rating_options.index(saved_rating) if saved_rating in rating_options else 0
            rating = st.radio(
                "How helpful was this plan?",
                options=rating_options,
                horizontal=True,
                index=default_rating_idx,
            )
            feedback_text = st.text_area(
                "Your feedback:",
                value=session.get("feedback", ""),
                placeholder="e.g., I prefer shorter indoor stretches instead of walking outside.",
                height=90,
            )
            submitted = st.form_submit_button("🔄 Submit Feedback & Generate Reflection", type="primary")

        if submitted:
            if not feedback_text.strip():
                st.warning("Please enter brief feedback before submitting.")
            else:
                with st.spinner("Reflecting on your session and saving preference memory..."):
                    combined_feedback = f"[{rating}] {feedback_text.strip()}"
                    reflection_raw = run_reflector(
                        session["symptoms"],
                        session["diagnosis"],
                        combined_feedback,
                    )
                    notice = pop_fallback_notice()
                    if notice:
                        st.session_state.fallback_notice = notice
                    session["feedback"] = feedback_text.strip()
                    session["feedback_rating"] = rating
                    session["reflection"] = reflection_raw
                    st.session_state.active_session = upsert_log(session)
                    reflection_data = parse_agent_json(reflection_raw, default={})
                st.success("✅ Feedback saved — future plans will automatically adapt to your preferences!")

        if reflection_data.get("reflection"):
            st.markdown("#### 🔍 AI Reflection & Improvement Notes")
            st.markdown(
                f'<div class="hm-card">{html.escape(str(reflection_data["reflection"]))}</div>',
                unsafe_allow_html=True,
            )

    # --- Tab 5: Insights & Trends ---
    with tab_insights:
        _render_insights_panel(load_logs())

    # Developer / Inspector expander
    with st.expander("🧾 Inspect Raw Agent JSON"):
        raw_view = {
            "symptoms": symptoms_data,
            "diagnosis": diagnosis_data,
            "plan": plan_data,
            "schedule": schedule_data,
            "reflection": reflection_data or None,
        }
        st.json(raw_view)

elif logs:
    # Even before starting a new check-in, let returning users inspect trends right away
    with st.expander(f"📊 View Wellness Insights & Trends ({len(logs)} saved check-in(s))", expanded=False):
        _render_insights_panel(logs)

# Footer disclaimer
st.markdown(
    """
    <div class="hm-footer">
        ⚠️ <strong>Medical Disclaimer:</strong> HealthMate AI is for educational and general wellness purposes only.
        It does not provide medical diagnoses or replace advice from a qualified healthcare professional.
    </div>
    """,
    unsafe_allow_html=True,
)
