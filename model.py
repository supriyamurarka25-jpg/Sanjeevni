import re
import warnings
from difflib import SequenceMatcher

import pandas as pd
from sklearn import tree
from sklearn.metrics import accuracy_score

warnings.filterwarnings("ignore")


SYMPTOMS = [
    'back_pain', 'constipation', 'abdominal_pain', 'diarrhoea', 'mild_fever', 'yellow_urine',
    'yellowing_of_eyes', 'acute_liver_failure', 'fluid_overload', 'swelling_of_stomach',
    'swelled_lymph_nodes', 'malaise', 'blurred_and_distorted_vision', 'phlegm', 'throat_irritation',
    'redness_of_eyes', 'sinus_pressure', 'runny_nose', 'congestion', 'chest_pain', 'weakness_in_limbs',
    'fast_heart_rate', 'pain_during_bowel_movements', 'pain_in_anal_region', 'bloody_stool',
    'irritation_in_anus', 'neck_pain', 'dizziness', 'cramps', 'bruising', 'obesity', 'swollen_legs',
    'swollen_blood_vessels', 'puffy_face_and_eyes', 'enlarged_thyroid', 'brittle_nails',
    'swollen_extremeties', 'excessive_hunger', 'extra_marital_contacts', 'drying_and_tingling_lips',
    'slurred_speech', 'knee_pain', 'hip_joint_pain', 'muscle_weakness', 'stiff_neck', 'swelling_joints',
    'movement_stiffness', 'spinning_movements', 'loss_of_balance', 'unsteadiness',
    'weakness_of_one_body_side', 'loss_of_smell', 'bladder_discomfort', 'foul_smell_of urine',
    'continuous_feel_of_urine', 'passage_of_gases', 'internal_itching', 'toxic_look_(typhos)',
    'depression', 'irritability', 'muscle_pain', 'altered_sensorium', 'red_spots_over_body', 'belly_pain',
    'abnormal_menstruation', 'dischromic _patches', 'watering_from_eyes', 'increased_appetite',
    'polyuria', 'family_history', 'mucoid_sputum', 'rusty_sputum', 'lack_of_concentration',
    'visual_disturbances', 'receiving_blood_transfusion', 'receiving_unsterile_injections', 'coma',
    'stomach_bleeding', 'distention_of_abdomen', 'history_of_alcohol_consumption', 'fluid_overload',
    'blood_in_sputum', 'prominent_veins_on_calf', 'palpitations', 'painful_walking', 'pus_filled_pimples',
    'blackheads', 'scurring', 'skin_peeling', 'silver_like_dusting', 'small_dents_in_nails',
    'inflammatory_nails', 'blister', 'red_sore_around_nose', 'yellow_crust_ooze'
]

DISEASES = [
    'Fungal infection', 'Allergy', 'GERD', 'Chronic cholestasis', 'Drug Reaction',
    'Peptic ulcer diseae', 'AIDS', 'Diabetes', 'Gastroenteritis', 'Bronchial Asthma',
    'Hypertension', 'Migraine', 'Cervical spondylosis', 'Paralysis (brain hemorrhage)', 'Jaundice',
    'Malaria', 'Chicken pox', 'Dengue', 'Typhoid', 'Hepatitis A', 'Hepatitis B', 'Hepatitis C',
    'Hepatitis D', 'Hepatitis E', 'Alcoholic hepatitis', 'Tuberculosis', 'Common Cold',
    'Pneumonia', 'Dimorphic hemmorhoids (piles)', 'Heart attack', 'Varicose veins',
    'Hypothyroidism', 'Hyperthyroidism', 'Hypoglycemia', 'Osteoarthristis', 'Arthritis',
    '(Vertigo) Paroymsal Positional Vertigo', 'Acne', 'Urinary tract infection', 'Psoriasis', 'Impetigo'
]

REMEDIES = [
    ['Tea tree oil', 'Garlic', 'Apple cider vinegar', 'Coconut oil'],
    ['Honey', 'Turmeric', 'Aloe vera', 'Quercetin'],
    ['Baking soda', 'Ginger', 'Chamomile tea', 'Licorice root'],
    ['Turmeric', 'Indian gooseberry', 'Chicory', 'Dandelion'],
    ['Aloe vera', 'Oatmeal bath', 'Baking soda', 'Coconut oil'],
    ['Licorice root', 'Bananas', 'Cabbage juice', 'Garlic'],
    ['Garlic', 'Echinacea', 'Mushrooms', 'Probiotics'],
    ['Cinnamon', 'Fenugreek', 'Gymnema', 'Bitter melon'],
    ['Ginger', 'Peppermint oil', 'Chamomile tea', 'Apple cider vinegar'],
    ['Honey', 'Ginger', 'Garlic', 'Eucalyptus oil'],
    ['Garlic', 'Hawthorn', 'Fish oil', 'Beet juice'],
    ['Ginger', 'Peppermint oil', 'Magnesium', 'Butterbur'],
    ['Turmeric', 'Ginger', 'Garlic', 'Epsom salt'],
    ['Ashwagandha', 'Ginkgo biloba', 'Ginger', 'Garlic'],
    ['Turmeric', 'Indian gooseberry', 'Papaya leaves', 'Lemon'],
    ['Cinnamon', 'Ginger', 'Grapefruit seed extract', 'Artemisia annua'],
    ['Oatmeal bath', 'Neem', 'Honey', 'Baking soda'],
    ['Papaya leaf juice', 'Neem', 'Giloy', 'Fenugreek'],
    ['Garlic', 'Ginger', 'Honey', 'Bananas'],
    ['Milk thistle', 'Garlic', 'Turmeric'],
    ['Milk thistle', 'Licorice root', 'Dandelion', 'Garlic'],
    ['Milk thistle', 'Licorice root', 'Dandelion', 'Turmeric'],
    ['Milk thistle', 'Licorice root', 'Dandelion', 'Garlic'],
    ['Milk thistle', 'Licorice root', 'Dandelion', 'Turmeric'],
    ['Milk thistle', 'Dandelion', 'Licorice root', 'Ginger'],
    ['Garlic', 'Ginger', 'Turmeric', 'Eucalyptus oil'],
    ['Honey', 'Ginger', 'Garlic', 'Echinacea'],
    ['Garlic', 'Ginger', 'Echinacea', 'Oregano oil'],
    ['Witch hazel', 'Aloe vera', 'Epsom salt', 'Garlic'],
    ['Cayenne pepper', 'Garlic', 'Ginger', 'Hawthorn'],
    ['Horse chestnut', 'Butchers broom', 'Grape seed extract', 'Witch hazel'],
    ['Ashwagandha', 'Selenium', 'Zinc', 'Coconut oil'],
    ['Lemon balm', 'Bugleweed', 'Motherwort', 'Magnesium'],
    ['Cinnamon', 'Gymnema', 'Fenugreek', 'Chromium'],
    ['Turmeric', 'Ginger', 'Willow bark', 'Epsom salt'],
    ['Turmeric', 'Ginger', 'Willow bark', 'Epsom salt'],
    ['Ginger', 'Coriander', 'Garlic', 'Vitamin D'],
    ['Tea tree oil', 'Aloe vera', 'Green tea', 'Zinc'],
    ['Cranberry juice', 'D-mannose', 'Vitamin C', 'Garlic'],
    ['Aloe vera', 'Oatmeal bath', 'Turmeric', 'Vitamin D'],
    ['Tea tree oil', 'Garlic', 'Manuka honey', 'Colloidal silver']
]

PROGNOSIS_MAP = {
    'Fungal infection': 0, 'Allergy': 1, 'GERD': 2, 'Chronic cholestasis': 3, 'Drug Reaction': 4,
    'Peptic ulcer diseae': 5, 'AIDS': 6, 'Diabetes ': 7, 'Gastroenteritis': 8, 'Bronchial Asthma': 9,
    'Hypertension ': 10, 'Migraine': 11, 'Cervical spondylosis': 12, 'Paralysis (brain hemorrhage)': 13,
    'Jaundice': 14, 'Malaria': 15, 'Chicken pox': 16, 'Dengue': 17, 'Typhoid': 18, 'hepatitis A': 19,
    'Hepatitis B': 20, 'Hepatitis C': 21, 'Hepatitis D': 22, 'Hepatitis E': 23, 'Alcoholic hepatitis': 24,
    'Tuberculosis': 25, 'Common Cold': 26, 'Pneumonia': 27, 'Dimorphic hemmorhoids(piles)': 28,
    'Heart attack': 29, 'Varicose veins': 30, 'Hypothyroidism': 31, 'Hyperthyroidism': 32,
    'Hypoglycemia': 33, 'Osteoarthristis': 34, 'Arthritis': 35, '(vertigo) Paroymsal  Positional Vertigo': 36,
    'Acne': 37, 'Urinary tract infection': 38, 'Psoriasis': 39, 'Impetigo': 40
}

PLACEHOLDER_VALUES = {"", "Select an option", None}
UNIQUE_SYMPTOMS = list(dict.fromkeys(SYMPTOMS))
SYMPTOM_SET = set(UNIQUE_SYMPTOMS)

# Common Indian-English and colloquial health phrasing normalizers.
TRANSCRIPT_REPLACEMENTS = {
    "loose motion": "diarrhoea",
    "loose motions": "diarrhoea",
    "stomach ache": "abdominal pain",
    "belly ache": "belly pain",
    "body pain": "muscle pain",
    "running nose": "runny nose",
    "nose running": "runny nose",
    "head ache": "headache",
    "chest burning": "chest pain",
    "gas problem": "passage of gases",
    "urine smell": "foul smell of urine",
    "blood in cough": "blood in sputum",
    "joint pain": "swelling joints",
    "skin rashes": "red spots over body",
    "high bp": "fast heart rate",
    "low sugar": "excessive hunger",
}

SYMPTOM_SYNONYMS = {
    "mild_fever": ["fever", "slight fever", "temperature"],
    "abdominal_pain": ["stomach pain", "tummy pain", "pain in stomach"],
    "runny_nose": ["cold", "nose block"],
    "throat_irritation": ["sore throat", "throat pain"],
    "dizziness": ["giddiness", "lightheadedness"],
    "muscle_pain": ["body ache", "body pain"],
    "chest_pain": ["chest tightness", "chest discomfort"],
    "weakness_in_limbs": ["weakness", "body weakness"],
    "shortness_of_breath": ["breathlessness"],
    "palpitations": ["heart pounding", "heart racing"],
}


def symptom_to_label(symptom_value: str) -> str:
    cleaned = symptom_value.replace("_", " ")
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned.title()


def _normalize_text(text: str) -> str:
    normalized = (text or "").lower()
    normalized = re.sub(r"[^a-z0-9\s]", " ", normalized)
    normalized = re.sub(r"\s+", " ", normalized).strip()
    return normalized


def normalize_transcript_text(transcript: str) -> str:
    normalized = _normalize_text(transcript)
    for source, target in TRANSCRIPT_REPLACEMENTS.items():
        pattern = rf"\b{re.escape(source)}\b"
        normalized = re.sub(pattern, target, normalized)
    return re.sub(r"\s+", " ", normalized).strip()


def get_symptom_catalog() -> list[dict]:
    return [
        {"value": symptom, "label": symptom_to_label(symptom)}
        for symptom in UNIQUE_SYMPTOMS
    ]


def normalize_symptom_inputs(raw_symptoms) -> list[str]:
    valid = []
    seen = set()
    for symptom in raw_symptoms:
        value = (symptom or "").strip()
        if value in PLACEHOLDER_VALUES or value not in SYMPTOM_SET:
            continue
        if value in seen:
            continue
        seen.add(value)
        valid.append(value)
    return valid


def _build_feature_vector(selected_symptoms: list[str]) -> list[int]:
    selected_set = set(selected_symptoms)
    return [1 if symptom in selected_set else 0 for symptom in SYMPTOMS]


def _symptom_score(transcript: str, symptom: str) -> float:
    phrase_candidates = [
        _normalize_text(symptom.replace("_", " ")),
        _normalize_text(symptom_to_label(symptom))
    ]
    for synonym in SYMPTOM_SYNONYMS.get(symptom, []):
        phrase_candidates.append(_normalize_text(synonym))

    best_score = 0.0
    transcript_words = set(transcript.split())

    for phrase in phrase_candidates:
        if not phrase:
            continue
        if phrase in transcript:
            return 1.0

        phrase_words = set(phrase.split())
        token_overlap = 0.0
        if phrase_words:
            token_overlap = len(phrase_words & transcript_words) / len(phrase_words)

        seq_ratio = SequenceMatcher(None, phrase, transcript).ratio()
        best_score = max(best_score, token_overlap, seq_ratio)

    return best_score


def transcript_symptom_candidates(transcript: str, limit: int = 5) -> list[dict]:
    normalized = normalize_transcript_text(transcript)
    if not normalized:
        return []

    candidates = []
    for symptom in UNIQUE_SYMPTOMS:
        score = _symptom_score(normalized, symptom)
        if score >= 0.35:
            candidates.append({
                "value": symptom,
                "label": symptom_to_label(symptom),
                "score": round(float(score), 2),
            })

    candidates.sort(key=lambda item: item["score"], reverse=True)
    return candidates[:limit]


def normalize_transcript_and_suggest(transcript: str, language: str = "en-IN", limit: int = 5) -> dict:
    normalized = normalize_transcript_text(transcript)
    candidates = transcript_symptom_candidates(normalized, limit=limit)
    top_score = candidates[0]["score"] if candidates else 0.0
    second_score = candidates[1]["score"] if len(candidates) > 1 else 0.0

    # Confirm if confidence is not clearly high.
    needs_confirmation = (top_score < 0.86) or ((top_score - second_score) < 0.12)
    if not candidates:
        needs_confirmation = True

    return {
        "language": language or "en-IN",
        "normalized_text": normalized,
        "symptom_candidates": candidates,
        "needs_confirmation": needs_confirmation,
    }


def _load_dataset(path: str) -> pd.DataFrame:
    frame = pd.read_csv(path)
    frame.replace({'prognosis': PROGNOSIS_MAP}, inplace=True)
    return frame


_TRAIN_DF = _load_dataset("Training.csv")
_TEST_DF = _load_dataset("Testing.csv")

X = _TRAIN_DF[SYMPTOMS]
y = _TRAIN_DF[["prognosis"]]
X_test = _TEST_DF[SYMPTOMS]
y_test = _TEST_DF[["prognosis"]]

DT_CLASSIFIER = tree.DecisionTreeClassifier(random_state=42)
DT_CLASSIFIER = DT_CLASSIFIER.fit(X, y)

y_pred = DT_CLASSIFIER.predict(X_test)
MODEL_ACCURACY = float(accuracy_score(y_test, y_pred))
MODEL_ACCURACY_COUNT = int(accuracy_score(y_test, y_pred, normalize=False))


def predict_from_symptoms(raw_symptoms) -> dict:
    selected_symptoms = normalize_symptom_inputs(raw_symptoms)
    if not selected_symptoms:
        return {
            "disease": "Cant be detected",
            "remedies": [],
            "confidence": 0.0,
            "matched_symptoms": [],
            "selected_symptoms": [],
        }

    vector = _build_feature_vector(selected_symptoms)
    input_frame = pd.DataFrame([vector], columns=SYMPTOMS)
    predicted_index = int(DT_CLASSIFIER.predict(input_frame)[0])
    probabilities = DT_CLASSIFIER.predict_proba(input_frame)[0]
    confidence = float(probabilities[predicted_index]) if len(probabilities) > predicted_index else 0.0

    if 0 <= predicted_index < len(DISEASES):
        disease_name = DISEASES[predicted_index]
        remedies = REMEDIES[predicted_index]
    else:
        disease_name = "Cant be detected"
        remedies = []

    return {
        "disease": disease_name,
        "remedies": remedies,
        "confidence": round(confidence, 3),
        "matched_symptoms": [symptom_to_label(symptom) for symptom in selected_symptoms],
        "selected_symptoms": selected_symptoms,
    }


def predict(sa, sb, sc, sd, se):
    result = predict_from_symptoms([sa, sb, sc, sd, se])
    remedy_output = result["remedies"] if result["remedies"] else "no home remedy"
    return {"Disease": result["disease"], "Remedy": remedy_output}
  

