import html
import uuid
from datetime import date, datetime, time, timezone
from typing import Any

import streamlit as st

from agents.behavior_coach_agent import run_behavior_coach
from agents.diagnosis_agent import run_diagnosis
from agents.intake_agent import run_symptoms_intake
from agents.planner_agent import run_planner_agent
from agents.reflector_agent import run_reflector
from utils.exporters import build_ics_calendar, build_markdown_report, parse_schedule_item
from utils.json_parser import parse_agent_json
from utils.logger import clear_logs, load_logs, upsert_log
from utils.safety import detect_red_flags
from utils.watsonx_client import get_runtime_mode, is_demo_mode

st.set_page_config(
    page_title="HealthMate AI",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
    .block-container {
        padding-top: 1.75rem;
        padding-bottom: 2.5rem;
        max-width: 1120px;
    }
    .hm-hero {
        padding: 1.4rem 1.6rem;
        border-radius: 16px;
        background: linear-gradient(135deg, rgba(13, 148, 136, 0.14), rgba(14, 165, 233, 0.08));
        border: 1px solid rgba(13, 148, 136, 0.28);
        margin-bottom: 1.25rem;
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
        font-size: 0.98rem;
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
    .hm-mode-dot {
        width: 8px;
        height: 8px;
        border-radius: 50%;
        background: #14b8a6;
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


def _init_state() -> None:
    defaults: dict[str, Any] = {
        "symptom_input": "",
        "active_session": None,
        "red_flags": [],
        "red_flag_input": "",
        "red_flag_override": False,
        "confirm_clear": False,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def _set_example_prompt(prompt_text: str) -> None:
    st.session_state.symptom_input = prompt_text
    st.session_state.red_flags = []
    st.session_state.red_flag_override = False


def _start_new_checkin() -> None:
    st.session_state.symptom_input = ""
    st.session_state.active_session = None
    st.session_state.red_flags = []
    st.session_state.red_flag_input = ""
    st.session_state.red_flag_override = False


def _load_history_session(record: dict[str, Any]) -> None:
    st.session_state.active_session = record
    st.session_state.symptom_input = record.get("user_input", "")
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


def _run_pipeline(user_input: str, profile: dict[str, Any]) -> dict[str, Any]:
    with st.status("Running HealthMate AI multi-agent pipeline...", expanded=True) as status:
        st.write("1/4 🩺 **Intake Agent** — structuring your symptoms and duration...")
        symptoms_raw = run_symptoms_intake(user_input, profile=profile)

        st.write("2/4 📋 **Triage Agent** — evaluating possible conditions & next steps...")
        diagnosis_raw = run_diagnosis(symptoms_raw, profile=profile)

        st.write("3/4 🧘 **Behavior Coach** — tailoring your daily health plan...")
        plan_raw = run_behavior_coach(diagnosis_raw, profile=profile)

        st.write("4/4 🗓️ **Planner Agent** — building your timed schedule...")
        schedule_raw = run_planner_agent(plan_raw, profile=profile)

        status.update(label="✅ Personalized health plan ready!", state="complete", expanded=False)

    session_record = {
        "id": uuid.uuid4().hex[:8],
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "user_input": user_input,
        "profile": profile,
        "symptoms": symptoms_raw,
        "diagnosis": diagnosis_raw,
        "plan": plan_raw,
        "schedule": schedule_raw,
        "feedback": "",
        "feedback_rating": "",
        "reflection": None,
    }
    return upsert_log(session_record)


_init_state()

# ---------------------------------------------------------------------------
# Sidebar: Mode, Personal Preferences & Session History
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### 🩺 HealthMate AI")
    mode_label = get_runtime_mode()
    if is_demo_mode():
        st.warning(
            f"**{mode_label}**\n\nUsing symptom-aware local mock responses. "
            "Add `API_KEY`, `PROJECT_ID`, and `URL` in `.env` (plus `ibm_watsonx_ai`) to switch to live IBM watsonx.ai.",
            icon="🧪",
        )
    else:
        st.success(f"**Connected:** {mode_label}", icon="🟢")

    if st.button("➕ New Check-In", use_container_width=True):
        _start_new_checkin()
        st.rerun()

    st.divider()
    st.markdown("#### ⚙️ Personal Preferences")
    st.caption("Used to tailor your health plan and daily schedule.")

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
    st.markdown(f"#### 🗂️ Session History ({len(logs)})")

    if not logs:
        st.caption("Your completed check-ins will appear here.")
    else:
        for idx, rec in enumerate(reversed(logs[-10:])):
            preview = (rec.get("user_input") or "Untitled session").strip().replace("\n", " ")
            if len(preview) > 40:
                preview = preview[:37] + "..."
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
st.markdown(
    f"""
    <div class="hm-hero">
        <div class="hm-hero-top">
            <div>
                <h1 class="hm-title">🏥 HealthMate AI</h1>
                <p class="hm-subtitle">
                    Multi-agent wellness triage, personalized daily health plans, and timed schedules.
                </p>
            </div>
            <div class="hm-mode-pill">
                <span class="hm-mode-dot {dot_cls}"></span>
                {html.escape(mode_label)}
            </div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Step 1: Symptom Input & Quick Examples
# ---------------------------------------------------------------------------
st.markdown("##### Quick examples")
sample_cols = st.columns(len(SAMPLE_PROMPTS))
for col, (btn_label, prompt_text) in zip(sample_cols, SAMPLE_PROMPTS):
    with col:
        st.button(
            btn_label,
            on_click=_set_example_prompt,
            args=(prompt_text,),
            use_container_width=True,
        )

user_input = st.text_area(
    "Describe your symptoms, how long they've lasted, and how intense they feel:",
    key="symptom_input",
    height=120,
    placeholder="Example: I've had a moderate headache and stiff neck for 2 days after working long hours at my computer...",
)

action_col1, action_col2 = st.columns([2, 5])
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
# Emergency Red-Flag Callout (when triggered)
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
        if st.button("I understand this is not medical care — preview general educational info anyway"):
            st.session_state.red_flag_override = True
            st.session_state.active_session = _run_pipeline(
                st.session_state.red_flag_input.strip(), profile_context
            )
            st.rerun()

# ---------------------------------------------------------------------------
# Step 2 & 3: Tabbed Results Dashboard (remains visible after feedback!)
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

    tab_overview, tab_plan, tab_schedule, tab_feedback = st.tabs(
        [
            "🩺 Triage & Overview",
            "✅ Daily Health Plan",
            "🗓️ Daily Schedule & Export",
            "💬 Feedback & Reflection",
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
                    <strong>Severity Level:</strong> {_severity_badge_html(str(symptoms_data.get("severity", "mild")))}
                </div>
                """,
                unsafe_allow_html=True,
            )

            follow_ups = symptoms_data.get("follow_up_questions") or []
            if follow_ups:
                st.markdown("#### Helpful Follow-Up Questions to Consider")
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

    # --- Tab 4: Feedback & Reflector (single-run, never hides other tabs) ---
    with tab_feedback:
        st.markdown("#### Share Feedback to Improve Future Sessions")
        st.caption(
            "Tell the AI Reflector Agent what worked or what felt off—your full plan and schedule stay available in the other tabs."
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
                placeholder="e.g., The schedule fits my morning nicely, but I prefer shorter indoor stretches instead of walking outside.",
                height=90,
            )
            submitted = st.form_submit_button("🔄 Submit Feedback & Generate Reflection", type="primary")

        if submitted:
            if not feedback_text.strip():
                st.warning("Please enter brief feedback before submitting.")
            else:
                with st.spinner("Reflecting on your session and saving feedback..."):
                    combined_feedback = f"[{rating}] {feedback_text.strip()}"
                    reflection_raw = run_reflector(
                        session["symptoms"],
                        session["diagnosis"],
                        combined_feedback,
                    )
                    session["feedback"] = feedback_text.strip()
                    session["feedback_rating"] = rating
                    session["reflection"] = reflection_raw
                    st.session_state.active_session = upsert_log(session)
                    reflection_data = parse_agent_json(reflection_raw, default={})
                st.success("✅ Feedback saved and reflection generated!")

        if reflection_data.get("reflection"):
            st.markdown("#### 🔍 AI Reflection & Improvement Notes")
            st.markdown(
                f'<div class="hm-card">{html.escape(str(reflection_data["reflection"]))}</div>',
                unsafe_allow_html=True,
            )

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
