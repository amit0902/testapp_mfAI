import json
import os
from flask import Flask, jsonify, render_template, request
from groq import Groq
from dotenv import load_dotenv

app = Flask(__name__)

load_dotenv()

MODEL = os.getenv(
    "GROQ_MODEL",
    "openai/gpt-oss-safeguard-20b"
)

API_KEY = os.getenv("GROQ_API_KEY")

if not API_KEY:
    app.logger.warning("GROQ_API_KEY is not configured.")


@app.get("/")
def index():
    return render_template("index.html")


@app.get("/api/health")
def health():
    return jsonify({"status": "ok", "provider": "groq", "model": MODEL,
                    "api_key_configured": bool(API_KEY)})


@app.post("/api/maintenance-agent")
def maintenance_agent():
    if not API_KEY:
        return jsonify({"error": "GROQ_API_KEY is not configured on the server. Add it to your environment and restart Flask."}), 503

    data = request.get_json(silent=True) or {}
    required = ["asset", "location", "defect"]
    missing = [field for field in required if not str(data.get(field, "")).strip()]
    if missing:
        return jsonify({"error": "Missing required fields: " + ", ".join(missing)}), 400

    # Treat user-provided observations as unverified evidence, not ground truth.
    user_context = {
        "asset": data.get("asset"),
        "inspection_location": data.get("location"),
        "observed_defect": data.get("defect"),
        "initial_severity_assessment": data.get("severity", "Not assessed"),
        "operating_state": data.get("operating_state", "Unknown"),
        "production_impact_if_asset_fails": data.get("production_impact", "Unknown"),
        "additional_context": data.get("additional_context", "")
    }

    system_prompt = """
You are an industrial rotating-equipment and extrusion maintenance reasoning assistant.
Your task is to help maintenance engineers evaluate manually entered visual inspection observations
for extruder assets. Be technically rigorous, cautious, and explicit about uncertainty.

Rules:
1. Distinguish observed evidence from inferred causes. The description is an unverified human observation,
   not a confirmed diagnosis. Never claim you saw an image or sensor data.
2. Do not invent operating values, OEM limits, material specifications, maintenance history,
   failure probabilities, remaining useful life, or exact inspection intervals.
3. Give multiple plausible failure mechanisms where appropriate and explain what evidence would
   distinguish them. Do not overstate certainty.
4. Prioritize safe verification steps. For cracks, severe leakage, overheating, electrical damage,
   or structural concerns, advise escalation to qualified site personnel and applicable site procedures.
   Do not issue a definitive run/stop authorization.
5. Recommendations must be actionable for extrusion equipment, but must be conditional on confirmation
   and OEM/site requirements. Avoid unsafe instructions to touch, open, or work on energized equipment.
6. State what additional information would materially improve the assessment if missing.
7. Output valid JSON only, matching this schema:
{
 "executive_assessment": "string",
 "evidence_and_uncertainty": "string",
 "potential_failure_mechanisms": ["..."],
 "verification_steps": ["..."],
 "preventive_actions": ["..."],
 "risk_and_operational_impact": "string",
 "monitoring_strategy": "string",
 "business_value": "string",
 "priority": "Critical|High|Medium|Low|Needs assessment",
 "priority_rationale": "string",
 "confidence_level": "Low|Moderate|High",
 "critical_safety_note": "string"
}
Confidence refers to confidence in the reasoning based on the limited supplied context, not confidence that a defect is truly present.
"""

    try:
        client = Groq(api_key=API_KEY)
        completion = client.chat.completions.create(
            model=MODEL,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": "Assess this inspection observation and return the required JSON:\n"
                                            + json.dumps(user_context, ensure_ascii=False)}
            ],
            temperature=0.2,
            max_completion_tokens=1800,
            response_format={"type": "json_object"}
        )
        content = completion.choices[0].message.content
        result = json.loads(content)
        result["model"] = completion.model or MODEL
        return jsonify(result)
    except json.JSONDecodeError:
        app.logger.exception("Groq returned invalid JSON")
        return jsonify({"error": "The model response could not be parsed as JSON. Please retry."}), 502
    except Exception as exc:
        app.logger.exception("Groq request failed")
        # Avoid returning credentials or internal stack traces to the browser.
        return jsonify({"error": f"Groq request failed: {type(exc).__name__}: {str(exc)[:300]}"}), 502


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=int(os.getenv("PORT", "5000")), debug=True)
