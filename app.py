import streamlit as st
from groq import Groq
import os
from dotenv import load_dotenv

load_dotenv()

# ---------------------------------------------------------
# GROQ CLIENT
# ---------------------------------------------------------

api_key = os.getenv("GROQ_API_KEY")

if not api_key:
    st.error(
        "GROQ_API_KEY is missing. Please add it to your .env file."
    )
    st.stop()

client = Groq(api_key=api_key)

MODEL = "openai/gpt-oss-120b"


# ---------------------------------------------------------
# PAGE CONFIGURATION
# ---------------------------------------------------------

st.set_page_config(
    page_title="AI Patient Consultation",
    page_icon="🩺",
    layout="centered"
)

st.title("🩺 Medidoc")
st.write(
    "Describe your health problem and the AI will ask relevant "
    "follow-up questions before providing general guidance."
)

st.warning(
    "This application is for informational purposes only and is "
    "not a substitute for diagnosis or treatment by a qualified doctor."
)


# ---------------------------------------------------------
# SESSION STATE
# ---------------------------------------------------------

if "conversation" not in st.session_state:
    st.session_state.conversation = []

if "started" not in st.session_state:
    st.session_state.started = False

if "finished" not in st.session_state:
    st.session_state.finished = False

if "recommendation" not in st.session_state:
    st.session_state.recommendation = None


# ---------------------------------------------------------
# PATIENT INFORMATION
# ---------------------------------------------------------

st.subheader("Patient Information")

patient_name = st.text_input(
    "Patient Name",
    placeholder="Enter patient name"
)

age = st.number_input(
    "Age",
    min_value=0,
    max_value=120,
    value=30
)

location = st.text_input(
    "Location",
    placeholder="Example: Mumbai, India"
)

issue = st.text_area(
    "What health problem are you experiencing?",
    placeholder="Example: I have had a headache and mild fever since yesterday."
)


# ---------------------------------------------------------
# SYSTEM PROMPT
# ---------------------------------------------------------

SYSTEM_PROMPT = """
You are an AI medical consultation assistant.

Your job is to conduct a structured preliminary conversation with a patient.

IMPORTANT:
- You are NOT a doctor.
- Do not claim to diagnose a disease.
- Do not prescribe prescription medicines or provide dosage instructions.
- Ask useful follow-up questions before giving general guidance.
- Ask ONE question at a time.
- Questions should depend on the patient's previous answers.
- Consider age, location, symptoms, duration, severity, associated symptoms,
  existing conditions, allergies, and medications when relevant.
- If symptoms suggest a potentially serious emergency, clearly advise the
  patient to seek urgent/emergency medical care.
- Do not unnecessarily ask unrelated questions.
- When you have enough information, stop asking questions.

When asking a question, return ONLY the question.

When enough information has been collected, return exactly:

CONSULTATION_COMPLETE

Do not provide the final recommendation until the application asks for it.
"""


# ---------------------------------------------------------
# GROQ FUNCTION
# ---------------------------------------------------------

def ask_groq(messages):

    response = client.chat.completions.create(
        model=MODEL,
        messages=messages,
        temperature=0.2,
        max_tokens=500
    )

    return response.choices[0].message.content.strip()


# ---------------------------------------------------------
# START CONSULTATION
# ---------------------------------------------------------

if st.button("🚀 Start Consultation", type="primary"):

    if not patient_name:
        st.error("Please enter the patient's name.")

    elif not issue:
        st.error("Please describe the patient's health problem.")

    else:

        st.session_state.started = True
        st.session_state.finished = False
        st.session_state.recommendation = None

        # Initial patient information
        patient_message = f"""
Patient Information:

Name: {patient_name}
Age: {age}
Location: {location}

Initial Health Issue:
{issue}
"""

        st.session_state.conversation = [
            {
                "role": "user",
                "content": patient_message
            }
        ]

        # Ask LLM for first follow-up question
        messages = [
            {
                "role": "system",
                "content": SYSTEM_PROMPT
            },
            {
                "role": "user",
                "content": patient_message
            }
        ]

        question = ask_groq(messages)

        st.session_state.conversation.append(
            {
                "role": "assistant",
                "content": question
            }
        )

        st.rerun()


# ---------------------------------------------------------
# DISPLAY CONVERSATION
# ---------------------------------------------------------

if st.session_state.started:

    st.divider()

    st.subheader("💬 Patient Consultation")

    for message in st.session_state.conversation:

        if message["role"] == "user":

            with st.chat_message("user"):
                st.write(message["content"])

        else:

            with st.chat_message("assistant"):
                st.write(message["content"])


# ---------------------------------------------------------
# PATIENT RESPONSE
# ---------------------------------------------------------

if (
    st.session_state.started
    and not st.session_state.finished
    and st.session_state.conversation
):

    last_message = st.session_state.conversation[-1]

    # Only display response box when assistant asked something
    if last_message["role"] == "assistant":

        st.divider()

        patient_response = st.text_area(
            "Patient Response",
            key=f"response_{len(st.session_state.conversation)}",
            placeholder="Type the patient's answer here..."
        )

        if st.button("➡️ Submit Response"):

            if not patient_response.strip():

                st.warning("Please enter a response.")

            else:

                # Add patient response
                st.session_state.conversation.append(
                    {
                        "role": "user",
                        "content": patient_response
                    }
                )

                # Build LLM conversation
                messages = [
                    {
                        "role": "system",
                        "content": SYSTEM_PROMPT
                    }
                ]

                messages.extend(
                    st.session_state.conversation
                )

                # Ask next question
                next_response = ask_groq(messages)

                if "CONSULTATION_COMPLETE" in next_response:

                    st.session_state.finished = True

                else:

                    st.session_state.conversation.append(
                        {
                            "role": "assistant",
                            "content": next_response
                        }
                    )

                st.rerun()


# ---------------------------------------------------------
# FINAL RECOMMENDATION
# ---------------------------------------------------------

if st.session_state.finished:

    st.divider()

    st.subheader("📋 Personalized Health Guidance")

    if st.session_state.recommendation is None:

        final_prompt = """
Based on the complete patient conversation, provide a structured
preliminary health guidance report.

Use the following format:

### Patient Summary
- Age:
- Main concern:
- Important symptoms:
- Duration:
- Relevant information:

### Possible Considerations
Explain what kinds of conditions could potentially be associated
with the symptoms, while clearly stating that this is not a diagnosis.

### General Self-Care
Provide safe, general measures that may help.

### When to Seek Medical Care
Clearly explain warning signs that require medical evaluation.

### Recommended Next Step
Explain whether the patient should consider:
- monitoring symptoms
- contacting a primary-care doctor
- seeing a specialist
- seeking urgent medical care

### Medication
Do NOT prescribe prescription medication or dosage.
If appropriate, mention that a clinician/pharmacist should determine
whether an over-the-counter treatment is suitable.

Keep the answer personalized to the patient's information.
"""

        messages = [
            {
                "role": "system",
                "content": final_prompt
            }
        ]

        messages.extend(
            st.session_state.conversation
        )

        recommendation = ask_groq(messages)

        st.session_state.recommendation = recommendation

    st.markdown(
        st.session_state.recommendation
    )


# ---------------------------------------------------------
# NEW CONSULTATION
# ---------------------------------------------------------

if st.session_state.started:

    st.divider()

    if st.button("🔄 Start New Consultation"):

        st.session_state.conversation = []
        st.session_state.started = False
        st.session_state.finished = False
        st.session_state.recommendation = None

        st.rerun()
