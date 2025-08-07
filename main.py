from utils.logger import append_log
from agents.intake_agent import run_symptoms_intake
from agents.diagnosis_agent import run_diagnosis
from agents.behavior_coach_agent import run_behavior_coach
from agents.planner_agent import run_planner_agent
from agents.reflector_agent import run_reflector

if __name__ == "__main__":
    print("🚀 Welcome to HealthMate AI - Powered by Watsonx\n")
    user_input = input("🧑‍⚕️ Please describe your symptoms: ")

    print("🤖 Step 1: Intake Agent processing user input...")
    symptoms_json = run_symptoms_intake(user_input)
    print(f"✅ Symptoms: {symptoms_json}\n")

    print("🩺 Step 2: Diagnosis Agent analyzing symptoms...")
    diagnosis_json = run_diagnosis(symptoms_json)
    print(f"✅ Diagnosis Suggestion: {diagnosis_json}\n")

    print("🧠 Step 3: Behavior Coach creating a daily plan...")
    plan_json = run_behavior_coach(diagnosis_json)
    print(f"✅ Daily Health Plan: {plan_json}\n")

    print("📅 Step 4: Planner Agent scheduling activities...")
    schedule_json = run_planner_agent(plan_json)
    print(f"✅ Schedule: {schedule_json}\n")

    user_feedback = input("💬 (Optional) Any feedback after following advice? ")

    print("🔁 Step 5: Reflector Agent reviewing feedback...")
    reflection_json = run_reflector(symptoms_json, diagnosis_json, user_feedback)
    print(f"✅ Reflection: {reflection_json}\n")

    # Log the entire interaction
    log_entry = {
        "user_input": user_input,
        "symptoms": symptoms_json,
        "diagnosis": diagnosis_json,
        "plan": plan_json,
        "schedule": schedule_json,
        "reflection": reflection_json,
        "feedback": user_feedback
    }

    append_log(log_entry)

