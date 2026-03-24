import os

import requests
from dotenv import load_dotenv
from flask import Flask, jsonify, redirect, render_template, request, url_for

from model import (
    get_symptom_catalog,
    normalize_symptom_inputs,
    normalize_transcript_and_suggest,
    predict_from_symptoms,
)

load_dotenv()

OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")
OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
OPENROUTER_MODEL = "nvidia/nemotron-nano-9b-v2:free"
DISCLAIMER_TEXT = (
    "This is an AI-assisted preliminary assessment, not a medical diagnosis. "
    "Please consult a certified doctor for examination and treatment."
)

DISEASE_RISK_RULES = {
    "high": {
        "diseases": {
            "Heart attack", "Pneumonia", "Dengue", "Malaria", "Typhoid", "Tuberculosis",
            "Paralysis (brain hemorrhage)", "Hepatitis A", "Hepatitis B", "Hepatitis C",
            "Hepatitis D", "Hepatitis E", "Alcoholic hepatitis", "AIDS"
        },
        "warning_signs": [
            "Severe chest pain, breathing difficulty, confusion, fainting, or persistent high fever.",
            "Continuous vomiting, blood in stool/sputum, dehydration, or sudden weakness in one side of body."
        ],
        "triage_message": "Seek medical consultation urgently, preferably today.",
    },
    "moderate": {
        "diseases": {
            "Hypertension", "Diabetes", "Bronchial Asthma", "Jaundice", "Urinary tract infection",
            "Hypoglycemia", "Varicose veins", "Cervical spondylosis"
        },
        "warning_signs": [
            "Worsening symptoms after 24-48 hours, persistent pain, or repeated dizziness.",
            "Any breathing discomfort, severe weakness, or inability to eat/drink normally."
        ],
        "triage_message": "Book a doctor appointment soon and monitor symptoms closely.",
    },
}

DOCTOR_SPECIALITY_MAP = {
    "Heart attack": "Cardiologist / Emergency Physician",
    "Hypertension": "General Physician / Cardiologist",
    "Diabetes": "Endocrinologist / General Physician",
    "Bronchial Asthma": "Pulmonologist",
    "Pneumonia": "Pulmonologist / General Physician",
    "Urinary tract infection": "General Physician / Urologist",
    "Arthritis": "Orthopedic Specialist / Rheumatologist",
    "Osteoarthristis": "Orthopedic Specialist",
    "Cervical spondylosis": "Orthopedic Specialist",
    "Hypothyroidism": "Endocrinologist",
    "Hyperthyroidism": "Endocrinologist",
    "Migraine": "Neurologist",
    "Paralysis (brain hemorrhage)": "Neurologist / Emergency Physician",
}

app = Flask(__name__)


def _ai_request(messages):
    if not OPENROUTER_API_KEY:
        return None

    try:
        response = requests.post(
            OPENROUTER_URL,
            headers={
                "Authorization": f"Bearer {OPENROUTER_API_KEY}",
                "Content-Type": "application/json",
            },
            json={
                "model": OPENROUTER_MODEL,
                "messages": messages,
            },
            timeout=15,
        )
        if response.status_code != 200:
            print(f"OpenRouter error: {response.status_code} - {response.text}")
            return None

        data = response.json()
        if "choices" in data and data["choices"]:
            return data["choices"][0]["message"]["content"].strip()
    except Exception as exc:
        print(f"OpenRouter request failed: {exc}")
    return None


def _devanagari_ratio(text):
    letters = [ch for ch in (text or "") if ch.isalpha()]
    if not letters:
        return 0.0
    devanagari_count = sum(1 for ch in letters if "\u0900" <= ch <= "\u097F")
    return devanagari_count / len(letters)


def _enforce_hindi_output(reply, user_message):
    if _devanagari_ratio(reply) >= 0.45:
        return reply

    rewrite_prompt = (
        "Rewrite the following medical response into clean Hindi using only Devanagari script.\n"
        "Rules:\n"
        "1) Use natural Hindi.\n"
        "2) Do not use English words unless unavoidable medical terms.\n"
        "3) Keep it concise and safe.\n"
        "4) Do not add extra diagnosis certainty.\n\n"
        f"User query: {user_message}\n"
        f"Draft response: {reply}"
    )
    rewritten = _ai_request([{"role": "user", "content": rewrite_prompt}])
    if rewritten and _devanagari_ratio(rewritten) >= 0.45:
        return rewritten

    return (
        "माफ़ कीजिए, मैं स्पष्ट हिंदी में उत्तर नहीं दे पाया। "
        "कृपया फिर से पूछें, मैं केवल हिंदी में उत्तर दूँगा।"
    )


def _fallback_explanation(disease_name, matched_symptoms):
    if not matched_symptoms:
        return (
            "No clear symptom pattern was detected. Please select clear symptoms and try again. "
            "If you are feeling unwell, consult a doctor for accurate diagnosis."
        )

    symptom_text = ", ".join(matched_symptoms)
    return (
        f"The predicted condition is {disease_name} based on symptoms like {symptom_text}. "
        "This result should be used only for early awareness and not as a final diagnosis."
    )


def _build_remedy_steps(remedies):
    if not remedies:
        return [
            "No specific home-care remedy is suggested for this symptom pattern. "
            "Please consult a certified doctor."
        ]

    steps = []
    for remedy in remedies:
        steps.append(
            f"{remedy}: Use as supportive home care in moderate quantity. "
            "Stop immediately if irritation or worsening symptoms appear."
        )
    return steps


def _risk_profile(disease_name):
    if disease_name in DISEASE_RISK_RULES["high"]["diseases"]:
        profile = DISEASE_RISK_RULES["high"]
        return "High", profile["warning_signs"], profile["triage_message"]
    if disease_name in DISEASE_RISK_RULES["moderate"]["diseases"]:
        profile = DISEASE_RISK_RULES["moderate"]
        return "Moderate", profile["warning_signs"], profile["triage_message"]

    return (
        "Low",
        [
            "Symptoms not improving in 2-3 days.",
            "Any severe pain, high fever, or breathing difficulty.",
        ],
        "Monitor symptoms and consult a doctor if condition worsens.",
    )


def _doctor_type(disease_name):
    return DOCTOR_SPECIALITY_MAP.get(disease_name, "General Physician")


def _build_prediction_report(prediction_result):
    disease_name = prediction_result["disease"]
    matched_symptoms = prediction_result["matched_symptoms"]
    remedies = prediction_result["remedies"]
    triage_level, warning_signs, triage_message = _risk_profile(disease_name)

    ai_explanation = None
    if disease_name != "Cant be detected":
        prompt = (
            f"Condition: {disease_name}\n"
            f"Symptoms: {', '.join(matched_symptoms) if matched_symptoms else 'Not enough symptoms'}\n"
            "Write 3 short and simple lines in plain English:\n"
            "1) What this condition generally means.\n"
            "2) Basic self-care at home.\n"
            "3) Why doctor consultation is important.\n"
            "Avoid diagnosis certainty and avoid markdown."
        )
        ai_explanation = _ai_request([{"role": "user", "content": prompt}])

    explanation = ai_explanation or _fallback_explanation(disease_name, matched_symptoms)

    return {
        "disease": disease_name,
        "confidence": prediction_result["confidence"],
        "explanation": explanation,
        "matched_symptoms": matched_symptoms,
        "remedies": remedies,
        "remedy_steps": _build_remedy_steps(remedies),
        "warning_signs": warning_signs,
        "triage_level": triage_level,
        "triage_message": triage_message,
        "doctor_type": _doctor_type(disease_name),
        "disclaimer": DISCLAIMER_TEXT,
    }


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/disease_detection', methods=['GET', 'POST'])
def disease_detection():
    symptom_catalog = get_symptom_catalog()
    form_values = ['Select an option'] * 5
    selected_symptoms = []
    prediction_report = None
    form_error = None

    if request.method == 'POST':
        raw_symptoms = [request.form.get(f's{i}', 'Select an option') for i in range(1, 6)]
        form_values = raw_symptoms
        selected_symptoms = normalize_symptom_inputs(raw_symptoms)

        if not selected_symptoms:
            form_error = "Please select at least one valid symptom before prediction."
        else:
            prediction_result = predict_from_symptoms(selected_symptoms)
            prediction_report = _build_prediction_report(prediction_result)

    return render_template(
        'Detection.html',
        symptom_catalog=symptom_catalog,
        form_values=form_values,
        selected_symptoms=selected_symptoms,
        prediction_report=prediction_report,
        form_error=form_error,
    )


@app.route('/disease_detection/reset', methods=['GET'])
def disease_detection_reset():
    return redirect(url_for('disease_detection'))


@app.route('/stt/normalize', methods=['POST'])
def stt_normalize():
    payload = request.get_json(silent=True) or {}
    transcript = (payload.get('transcript') or "").strip()
    language = (payload.get('language') or "en-IN").strip()

    if not transcript:
        return jsonify({
            "language": language or "en-IN",
            "normalized_text": "",
            "symptom_candidates": [],
            "needs_confirmation": True,
            "error": "Transcript is empty.",
        }), 400

    result = normalize_transcript_and_suggest(transcript, language=language, limit=5)
    return jsonify(result)


@app.route('/chatbot', methods=['POST'])
def chatbot():
    payload = request.get_json(silent=True) or {}
    user_message = (payload.get('message') or '').strip()
    language = payload.get('language', 'Auto-Detect')

    if not user_message:
        return jsonify({"reply": "Please type or speak a message first."}), 400

    if language == "Hindi":
        system_prompt = (
            "You are a helpful medical assistant.\n"
            "You must reply ONLY in Hindi written in Devanagari script.\n"
            "Do not use Hinglish, Roman Hindi, or mixed-language text.\n"
            "Keep answers short, medically safe, and suggest doctor consultation when needed."
        )
    elif language == "English":
        system_prompt = (
            "You are a helpful medical assistant. Reply in simple English. "
            "Keep answers short and safe, and recommend doctor consultation when needed."
        )
    else:
        system_prompt = (
            "You are a helpful medical assistant. Identify user language and reply in the same language. "
            "Keep answers short and safe, and recommend doctor consultation when needed."
        )

    reply = _ai_request([
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_message},
    ])

    if not reply:
        reply = "Sorry, I am unable to respond right now. Please try again in a moment."
    elif language == "Hindi":
        reply = _enforce_hindi_output(reply, user_message)

    return jsonify({"reply": reply})


if __name__ == '__main__':
    app.run(debug=True)
