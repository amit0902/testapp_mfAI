
import os
import json
import streamlit as st

from utils.groq_llm import GroqChatLLM


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Manufacturing Asset Intelligence",
    page_icon="🏭",
    layout="wide"
)

st.title("🏭 Manufacturing Asset Intelligence")
st.caption("AI-powered preventive maintenance assistant for extrusion equipment")


# --------------------------------------------------
# STREAMLIT CLOUD SECRETS
# --------------------------------------------------

# Streamlit Cloud secrets are not automatically
# exposed as environment variables.

if "GROQ_API_KEY" in st.secrets:
    os.environ["GROQ_API_KEY"] = st.secrets["GROQ_API_KEY"]

if "GROQ_MODEL" in st.secrets:
    os.environ["GROQ_MODEL"] = st.secrets["GROQ_MODEL"]


# --------------------------------------------------
# GROQ CONFIGURATION
# --------------------------------------------------

MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")


# --------------------------------------------------
# MAINTENANCE REASONING PROMPT
# --------------------------------------------------

SYSTEM_PROMPT = """
You are an industrial maintenance and extrusion equipment
reasoning assistant.

Analyze manually entered visual inspection observations
for manufacturing equipment.

Rules:

1. Treat user observations as unverified evidence.
2. Distinguish observed defects from inferred causes.
3. Never invent OEM limits, failure probabilities,
   remaining useful life or maintenance history.
4. Provide multiple plausible failure mechanisms.
5. Explain verification steps for each suspected mechanism.
6. Recommend actionable preventive maintenance.
7. Identify production risks and business impact.
8. Do not issue definitive run/stop authorization.
9. Escalate critical safety concerns to qualified personnel.
10. Explicitly state uncertainty and missing information.

Return valid JSON only using this structure:

{
    "executive_assessment": "string",
    "evidence_and_uncertainty": "string",
    "potential_failure_mechanisms": ["string"],
    "verification_steps": ["string"],
    "preventive_actions": ["string"],
    "risk_and_operational_impact": "string",
    "monitoring_strategy": "string",
    "business_value": "string",
    "priority": "Critical|High|Medium|Low|Needs assessment",
    "priority_rationale": "string",
    "confidence_level": "Low|Moderate|High",
    "critical_safety_note": "string"
}
"""


# --------------------------------------------------
# INPUT FORM
# --------------------------------------------------

st.subheader("Equipment Inspection Details")

with st.form("maintenance_form"):

    col1, col2 = st.columns(2)

    with col1:

        asset = st.selectbox(
            "Equipment",
            [
                "Extruder drive motor",
                "Extruder gearbox",
                "Extruder barrel and heating zones",
                "Screw and screw tip",
                "Thrust bearing assembly",
                "Cooling fan / blower",
                "Die head and adapter",
                "Feed throat / hopper"
            ]
        )

        location = st.selectbox(
            "Inspection Location",
            [
                "Motor housing",
                "Gearbox housing",
                "Barrel surface",
                "Heating zone",
                "Screw assembly",
                "Bearing assembly",
                "Die head",
                "Feed throat"
            ]
        )

        severity = st.selectbox(
            "Initial Severity",
            ["Not assessed", "Low", "Medium", "High", "Critical"]
        )

    with col2:

        operating_state = st.selectbox(
            "Operating State",
            [
                "Running",
                "Idle",
                "Under maintenance",
                "Unknown"
            ]
        )

        production_impact = st.selectbox(
            "Production Impact if Asset Fails",
            [
                "Low",
                "Medium",
                "High",
                "Critical",
                "Unknown"
            ]
        )

    defect = st.text_area(
        "Observed Defect",
        placeholder=(
            "Example: Oil leakage observed near the gearbox "
            "output shaft. Dark oil stains are visible around "
            "the shaft seal."
        ),
        height=130
    )

    additional_context = st.text_area(
        "Additional Context",
        placeholder=(
            "Enter operating conditions, previous observations, "
            "inspection history or other relevant information."
        )
    )

    submitted = st.form_submit_button(
        "Generate Maintenance Assessment",
        use_container_width=True
    )


# --------------------------------------------------
# LLM EXECUTION
# --------------------------------------------------

if submitted:

    if not defect.strip():
        st.warning("Please enter an observed defect.")

    elif not os.getenv("GROQ_API_KEY"):
        st.error("Groq API key is not configured.")

    else:

        user_context = {
            "asset": asset,
            "inspection_location": location,
            "observed_defect": defect,
            "initial_severity_assessment": severity,
            "operating_state": operating_state,
            "production_impact_if_asset_fails": production_impact,
            "additional_context": additional_context
        }

        user_prompt = (
            "Assess this inspection observation and return "
            "the required JSON:\n"
            + json.dumps(user_context, ensure_ascii=False)
        )

        try:

            with st.spinner(
                "Maintenance agents are analyzing the observation..."
            ):

                llm = GroqChatLLM(
                    model=MODEL,
                    temperature=0.2
                )

                response = llm.invoke(
                    system_prompt=SYSTEM_PROMPT,
                    user_prompt=user_prompt
                )

                if not response:
                    raise ValueError("Empty response received from Groq.")

                result = json.loads(response)

                if not isinstance(result, dict):
                    raise ValueError("Expected a JSON object.")

            st.success("Maintenance assessment generated successfully.")

            # ------------------------------------------
            # EXECUTIVE ASSESSMENT
            # ------------------------------------------

            st.subheader("Executive Assessment")

            st.write(result.get("executive_assessment", "Not available"))

            col1, col2 = st.columns(2)

            with col1:
                st.metric(
                    "Maintenance Priority",
                    result.get("priority", "Not assessed")
                )

            with col2:
                st.metric(
                    "Reasoning Confidence",
                    result.get("confidence_level", "Not assessed")
                )

            # ------------------------------------------
            # DETAILED REASONING
            # ------------------------------------------

            sections = [
                ("Evidence and Uncertainty", "evidence_and_uncertainty"),
                ("Potential Failure Mechanisms", "potential_failure_mechanisms"),
                ("Verification Steps", "verification_steps"),
                ("Preventive Maintenance Actions", "preventive_actions"),
                ("Risk and Operational Impact", "risk_and_operational_impact"),
                ("Monitoring Strategy", "monitoring_strategy"),
                ("Business Value", "business_value"),
                ("Priority Rationale", "priority_rationale"),
                ("Critical Safety Note", "critical_safety_note")
            ]

            for title, key in sections:

                with st.expander(title, expanded=True):

                    value = result.get(key, "Not available")

                    if isinstance(value, list):
                        for item in value:
                            st.markdown(f"- {item}")
                    else:
                        st.write(value)

            # ------------------------------------------
            # MODEL INFORMATION
            # ------------------------------------------

            st.caption(f"LLM Model: {MODEL}")

            with st.expander("View Raw LLM Response"):
                st.json(result)

        except json.JSONDecodeError:
            st.error("The LLM returned invalid JSON. Please retry.")

        except Exception:
            st.error(
                "Unable to generate the maintenance assessment. "
                "Check the application logs for details."
            )
            st.exception(Exception("Maintenance assessment failed"))
