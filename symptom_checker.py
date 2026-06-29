"""
symptom_checker.py
------------------
Loads the saved ML model and exposes a predict() function
that accepts a comma-separated string of symptoms and returns
{ disease, confidence, top_predictions }.
"""

import os
import pickle
import re
import numpy as np

MODEL_DIR  = os.path.join(os.path.dirname(__file__), "models")
MODEL_PATH = os.path.join(MODEL_DIR, "disease_model.pkl")
META_PATH  = os.path.join(MODEL_DIR, "model_meta.pkl")

_model = None
_meta  = None

STOPWORDS = {
    "a", "an", "and", "any", "are", "can", "could", "do", "does", "for",
    "from", "have", "having", "how", "i", "im", "in", "is", "it", "me",
    "my", "of", "on", "or", "please", "should", "the", "to", "what",
    "when", "where", "with", "you",
}

SYMPTOM_ALIASES = {
    "body ache": "body_ache",
    "body pain": "body_ache",
    "breathing problem": "difficulty_breathing",
    "breathing problems": "difficulty_breathing",
    "burning urine": "burning_urination",
    "chest tight": "chest_tightness",
    "cold": "runny_nose",
    "high temperature": "high_fever",
    "loose motion": "diarrhea",
    "loose motions": "diarrhea",
    "loss of smell": "loss_of_smell",
    "loss of taste": "loss_of_taste",
    "muscle ache": "muscle_pain",
    "nose bleed": "nosebleed",
    "pain while urinating": "painful_urination",
    "short breath": "shortness_of_breath",
    "shortness breath": "shortness_of_breath",
    "sore throat": "sore_throat",
    "stomach ache": "stomach_pain",
    "stomach pain": "stomach_pain",
    "temperature": "fever",
    "tired": "fatigue",
    "tiredness": "fatigue",
    "vomit": "vomiting",
    "weak": "weakness",
}


def _load_model():
    """Lazy-load model and metadata (loaded once per process)."""
    global _model, _meta
    if _model is None:
        if not os.path.exists(MODEL_PATH):
            raise FileNotFoundError(
                "Model not found. Run:  python model_training.py"
            )
        with open(MODEL_PATH, "rb") as f:
            _model = pickle.load(f)
        with open(META_PATH, "rb") as f:
            _meta = pickle.load(f)
    return _model, _meta


def _normalise_text(value: str) -> str:
    value = value.lower().replace("_", " ").replace("-", " ")
    value = re.sub(r"[^a-z0-9\s,]", " ", value)
    return re.sub(r"\s+", " ", value).strip()


def _parse_symptoms(symptoms_input: str, all_symptoms: list) -> list:
    """Extract recognised symptoms from natural-language or comma-separated input."""
    text = _normalise_text(symptoms_input)
    if not text:
        return []

    matches = []
    protected = f" {text} "

    symptom_phrases = sorted(
        ((sym, sym.replace("_", " ")) for sym in all_symptoms),
        key=lambda item: len(item[1]),
        reverse=True,
    )

    for sym, phrase in symptom_phrases:
        pattern = rf"(?<![a-z0-9]){re.escape(phrase)}(?![a-z0-9])"
        found = re.search(pattern, protected)
        if found:
            matches.append((found.start(), sym))
            protected = re.sub(pattern, " ", protected)

    for phrase, canonical in sorted(SYMPTOM_ALIASES.items(), key=lambda item: len(item[0]), reverse=True):
        if canonical not in all_symptoms or canonical in matches:
            continue
        pattern = rf"(?<![a-z0-9]){re.escape(phrase)}(?![a-z0-9])"
        found = re.search(pattern, protected)
        if found:
            matches.append((found.start(), canonical))
            protected = re.sub(pattern, " ", protected)

    if matches:
        ordered = [sym for _, sym in sorted(matches, key=lambda item: item[0])]
        return list(dict.fromkeys(ordered))

    tokens = [
        token for token in re.split(r"[\s,]+", text)
        if len(token) >= 3 and token not in STOPWORDS
    ]
    return list(dict.fromkeys(tokens))


def _build_feature_vector(symptom_tokens: list, all_symptoms: list) -> np.ndarray:
    """Convert symptom tokens to binary feature vector."""
    vec = np.zeros(len(all_symptoms), dtype=float)
    matched = []
    for token in symptom_tokens:
        if token in all_symptoms:
            vec[all_symptoms.index(token)] = 1
            if token not in matched:
                matched.append(token)
        else:
            candidates = [
                sym for sym in all_symptoms
                if len(token) >= 4 and (token == sym or token in sym.split("_"))
            ]
            if len(candidates) == 1:
                sym = candidates[0]
                if sym not in matched:
                    vec[all_symptoms.index(sym)] = 1
                    matched.append(sym)
    return vec, matched


def _score_diseases(matched: list, disease_symptoms: dict) -> list:
    """Rank diseases by transparent symptom overlap."""
    matched_set = set(matched)
    ranked = []

    for disease, symptoms in disease_symptoms.items():
        symptom_set = set(symptoms)
        overlap = matched_set & symptom_set
        if not overlap:
            continue

        user_coverage = len(overlap) / len(matched_set)
        disease_coverage = len(overlap) / len(symptom_set)
        score = (0.8 * user_coverage) + (0.2 * disease_coverage)
        ranked.append({
            "disease": disease,
            "probability": round(score * 100, 1),
            "matched_count": len(overlap),
        })

    return sorted(
        ranked,
        key=lambda item: (item["probability"], item["matched_count"], item["disease"]),
        reverse=True,
    )


def predict(symptoms_input: str) -> dict:
    """
    Main prediction function.

    Parameters
    ----------
    symptoms_input : str
        Comma or space-separated symptom string, e.g. "fever, cough, headache"

    Returns
    -------
    dict with keys:
        disease         – most likely disease (str)
        confidence      – probability 0-100 (float)
        matched_symptoms – list of recognised symptom names
        top_predictions  – list of (disease, probability%) dicts
        error           – error message if prediction failed (str | None)
    """
    try:
        model, meta = _load_model()
        all_symptoms = meta["all_symptoms"]
        le           = meta["label_encoder"]

        tokens = _parse_symptoms(symptoms_input, all_symptoms)
        if not tokens:
            return {"error": "Please enter clear symptoms such as fever, cough, headache.", "disease": None, "confidence": 0}

        vec, matched = _build_feature_vector(tokens, all_symptoms)

        if vec.sum() == 0:
            return {
                "error": "No recognised symptoms found. Try entries like fever, cough, headache, fatigue.",
                "disease": None,
                "confidence": 0,
                "matched_symptoms": [],
            }

        if len(matched) < 2:
            return {
                "error": (
                    "Only one recognised symptom was found. Please add at least one more symptom, "
                    "for example: fever, cough, headache."
                ),
                "disease": None,
                "confidence": 0,
                "matched_symptoms": matched,
                "needs_more_symptoms": True,
            }

        disease_symptoms = meta.get("disease_symptoms")
        if disease_symptoms:
            ranked = _score_diseases(matched, disease_symptoms)
            top_predictions = [
                {"disease": item["disease"], "probability": item["probability"]}
                for item in ranked[:5]
            ]
            best_disease = top_predictions[0]["disease"]
            confidence = top_predictions[0]["probability"]
        else:
            proba = model.predict_proba(vec.reshape(1, -1))[0]
            top_idx = np.argsort(proba)[::-1][:5]
            top_predictions = [
                {"disease": le.classes_[i], "probability": round(proba[i] * 100, 1)}
                for i in top_idx if proba[i] > 0.01
            ]
            best_disease = le.classes_[top_idx[0]]
            confidence = round(proba[top_idx[0]] * 100, 1)

        return {
            "disease"          : best_disease,
            "confidence"       : confidence,
            "matched_symptoms" : matched,
            "needs_more_symptoms": len(matched) < 2,
            "uncertainty_note" : (
                "Several conditions share these symptoms. Review the alternative diagnoses and consult a clinician for a real diagnosis."
                if len(top_predictions) > 1 and abs(top_predictions[0]["probability"] - top_predictions[1]["probability"]) < 5
                else None
            ),
            "top_predictions"  : top_predictions,
            "error"            : None,
        }

    except FileNotFoundError as e:
        return {"error": str(e), "disease": None, "confidence": 0}
    except Exception as e:
        return {"error": f"Prediction error: {e}", "disease": None, "confidence": 0}


if __name__ == "__main__":
    result = predict("fever, cough, headache, fatigue")
    print(result)
