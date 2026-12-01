# Manufacturing Asset Intelligence – Groq LLM prototype

This version focuses on validating LLM-generated preventive maintenance recommendations for extrusion equipment. It uses manual defect observations; no camera, image model, or computer-vision inference is included.

## 1. Setup

Python 3.10+ is recommended.

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# Linux / WSL:
source .venv/bin/activate

pip install -r requirements.txt
```

## 2. Configure Groq

Copy `.env.example` to `.env`, then add your Groq API key:

```env
GROQ_API_KEY=your_actual_key
GROQ_MODEL=llama-3.3-70b-versatile
PORT=5000
```

Do not put the API key in HTML or JavaScript, and do not commit `.env` to source control. The API key stays on the Flask server.

## 3. Run

```bash
python -m flask --app app run
```

Or:

```bash
python app.py
```

Open http://127.0.0.1:5000

## 4. What is implemented

- Manual defect entry with extrusion equipment categories and inspection locations.
- Context fields for initial severity, operating state, production impact and additional observations.
- Flask endpoint `/api/maintenance-agent`.
- Groq Chat Completions integration with a JSON response contract.
- Structured maintenance reasoning: evidence/uncertainty, failure mechanisms, verification, preventive actions, risk, monitoring and business value.
- API key is read from server environment, never exposed to the browser.

## 5. Model configuration

The default model is `llama-3.3-70b-versatile`. Change `GROQ_MODEL` in `.env` to another currently available Groq chat model if needed. Confirm current model availability in Groq's model documentation.

## Important limitations

This is a reasoning prototype, not a validated maintenance decision system. The model only sees the manual text entered by the user. It does not inspect images, retrieve OEM manuals, access CMMS history, read PLC/SCADA values, or calculate remaining useful life. Verify all recommendations against OEM documentation, plant procedures and qualified maintenance personnel. The app must not be used to make autonomous shutdown or safe-to-run decisions.
