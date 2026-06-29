"""
ai_suggestions.py
-----------------
Generates health suggestions from a curated medical knowledge base.
This avoids unsafe or repetitive text generation for health advice.
"""

from __future__ import annotations
import os

BASE_DIR = os.path.dirname(__file__)
CACHE_DIR = os.path.join(BASE_DIR, ".cache", "huggingface")
os.makedirs(CACHE_DIR, exist_ok=True)
os.environ.setdefault("HF_HOME", CACHE_DIR)
os.environ.setdefault("TRANSFORMERS_CACHE", os.path.join(CACHE_DIR, "transformers"))
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

# ── rule-based fallback suggestions ───────────────────────────────────────────
FALLBACK_SUGGESTIONS: dict[str, list[str]] = {
    "Flu": [
        "Rest as much as possible and stay hydrated.",
        "Take over-the-counter fever reducers as directed.",
        "Avoid contact with others to prevent spreading the infection.",
        "Consult a doctor if symptoms worsen or last more than 7 days.",
    ],
    "Common Cold": [
        "Drink warm fluids like herbal tea, broth, or warm water with honey.",
        "Get adequate sleep to help your immune system recover.",
        "Use saline nasal drops to relieve congestion.",
        "Consult a doctor if you develop a high fever or symptoms persist.",
    ],
    "Dengue": [
        "Seek immediate medical attention — dengue can be life-threatening.",
        "Stay well-hydrated with water, juices, and oral rehydration salts.",
        "Rest completely and avoid aspirin or ibuprofen (use paracetamol only).",
        "Monitor platelet count regularly under medical supervision.",
    ],
    "Malaria": [
        "Visit a healthcare facility immediately for blood tests.",
        "Take prescribed anti-malarial drugs as directed by your doctor.",
        "Stay hydrated and rest in a mosquito-free environment.",
        "Use mosquito nets and repellents to prevent re-infection.",
    ],
    "Typhoid": [
        "Start antibiotic treatment as prescribed by your doctor.",
        "Eat light, easily digestible foods; avoid raw or street food.",
        "Ensure complete rest and stay well-hydrated.",
        "Practice strict hand hygiene to prevent spreading the infection.",
    ],
    "Pneumonia": [
        "See a doctor immediately — pneumonia can require hospitalisation.",
        "Take prescribed antibiotics for the full course even if you feel better.",
        "Rest, stay warm, and drink plenty of fluids.",
        "Monitor oxygen levels and seek emergency care if breathing worsens.",
    ],
    "COVID-19": [
        "Isolate yourself immediately to prevent spreading the virus.",
        "Monitor your oxygen saturation with a pulse oximeter if available.",
        "Rest, hydrate, and take fever-reducers as needed.",
        "Seek emergency care if you experience difficulty breathing.",
    ],
    "Diabetes": [
        "Monitor blood glucose levels regularly.",
        "Follow a low-glycaemic diet rich in vegetables, whole grains, and lean protein.",
        "Take medications or insulin as prescribed by your endocrinologist.",
        "Exercise regularly and maintain a healthy body weight.",
    ],
    "Hypertension": [
        "Reduce sodium intake to less than 2,300 mg per day.",
        "Exercise moderately for at least 30 minutes on most days.",
        "Take antihypertensive medications as prescribed.",
        "Monitor blood pressure regularly and manage stress effectively.",
    ],
    "Asthma": [
        "Always carry your rescue inhaler when going out.",
        "Identify and avoid known triggers (dust, pollen, cold air).",
        "Follow your doctor's long-term controller medication plan.",
        "Seek emergency care if breathing does not improve with your inhaler.",
    ],
    "Arthritis": [
        "Apply warm or cold compresses to affected joints for relief.",
        "Engage in gentle low-impact exercises like swimming or yoga.",
        "Take prescribed anti-inflammatory medications.",
        "Consult a rheumatologist for specialised treatment plans.",
    ],
    "Migraine": [
        "Rest in a quiet, dark room during an episode.",
        "Apply a cold or warm compress to your forehead.",
        "Stay well-hydrated and avoid known triggers such as caffeine or bright lights.",
        "Consult a neurologist for preventive medication if migraines are frequent.",
    ],
    "Gastroenteritis": [
        "Stay hydrated with oral rehydration solution to replace lost fluids.",
        "Eat small, bland meals like toast, rice, bananas, and applesauce (BRAT diet).",
        "Avoid dairy, fatty, or spicy foods until fully recovered.",
        "Seek medical care if you notice blood in stool or cannot keep fluids down.",
    ],
    "Urinary Tract Infection": [
        "Drink at least 8-10 glasses of water daily to flush bacteria.",
        "Take the full course of prescribed antibiotics.",
        "Avoid caffeine, alcohol, and spicy foods which can irritate the bladder.",
        "See a doctor promptly to prevent the infection from reaching the kidneys.",
    ],
    "Anemia": [
        "Eat iron-rich foods: red meat, leafy greens, beans, and fortified cereals.",
        "Take prescribed iron or vitamin B12 supplements.",
        "Avoid tea and coffee with meals as they inhibit iron absorption.",
        "Follow up regularly with blood tests to monitor haemoglobin levels.",
    ],
    "Tuberculosis": [
        "Begin DOTS (Directly Observed Therapy) as prescribed — complete the full 6-month course.",
        "Wear a mask in public to prevent spreading the bacteria.",
        "Eat a nutritious diet rich in protein and vitamins.",
        "Isolate from vulnerable individuals (elderly, children, immunocompromised).",
    ],
    "Jaundice": [
        "Rest completely and avoid all alcohol.",
        "Eat easily digestible foods like rice, fruits, and vegetables.",
        "Stay well-hydrated with water and fresh juices.",
        "Seek immediate medical care to determine and treat the underlying cause.",
    ],
    "Chickenpox": [
        "Apply calamine lotion to relieve itching; avoid scratching blisters.",
        "Take prescribed antiviral medications if caught early.",
        "Stay isolated until all blisters have crusted over.",
        "Keep nails short and clean to minimise infection risk from scratching.",
    ],
    "Measles": [
        "Rest in a well-lit room (light sensitivity is common).",
        "Stay hydrated and take vitamin A supplements as prescribed.",
        "Isolate to prevent spreading the virus to unvaccinated individuals.",
        "Monitor for complications such as ear infections or pneumonia.",
    ],
}

DEFAULT_SUGGESTION = [
    "Please consult a qualified healthcare professional for accurate diagnosis.",
    "Rest and stay hydrated.",
    "Monitor your symptoms and seek emergency care if they worsen rapidly.",
    "Do not self-medicate without professional guidance.",
]

def get_suggestions(disease: str, symptoms: list[str]) -> dict:
    """
    Generate AI health suggestions for the predicted disease.

    Returns
    -------
    dict with keys:
        suggestions  – list of suggestion strings
        source       – 'knowledge_base'
    """
    suggestions = FALLBACK_SUGGESTIONS.get(disease, DEFAULT_SUGGESTION)
    return {"suggestions": suggestions, "source": "knowledge_base"}


def get_chatbot_response(user_message: str) -> str:
    """
    Return deterministic general health guidance for common questions.
    """
    msg = user_message.lower()

    if any(w in msg for w in ["fever", "temperature", "high temp"]):
        return ("For fever: rest, drink plenty of fluids, and take paracetamol if needed. "
                "Consult a doctor if it exceeds 103°F (39.4°C) or lasts more than 3 days.")
    if any(w in msg for w in ["cough", "cold", "congestion"]):
        return ("For cough/cold: stay hydrated with warm fluids, use honey-lemon tea, "
                "and get adequate rest. See a doctor if the cough persists beyond 2 weeks.")
    if any(w in msg for w in ["headache", "migraine", "head pain"]):
        return ("For headache: rest in a dark quiet room, apply a cold compress, "
                "and stay hydrated. Avoid screens. Seek care for sudden severe headaches.")
    if any(w in msg for w in ["stomach", "vomit", "nausea", "diarrhoea", "diarrhea"]):
        return ("For digestive issues: sip oral rehydration solution, eat the BRAT diet "
                "(bananas, rice, applesauce, toast), and rest. Seek care if symptoms persist > 2 days.")
    if any(w in msg for w in ["chest", "breath", "breathe", "oxygen"]):
        return ("Chest pain or difficulty breathing can be serious. "
                "Seek emergency medical care immediately if symptoms are severe.")
    if any(w in msg for w in ["diet", "eat", "food", "nutrition"]):
        return ("For general immunity support, choose varied foods: citrus fruits, berries, leafy greens, "
                "beans, lentils, curd or yogurt, nuts, seeds, eggs, fish, or lean protein. No single food "
                "prevents illness, so combine good nutrition with sleep, hydration, and vaccination when advised.")
    if any(w in msg for w in ["immunity", "immune", "boost"]):
        return ("Immunity is best supported by a balanced routine: eat fruits and vegetables, include protein "
                "such as pulses, eggs, fish, or lean meat, get 7-9 hours of sleep, exercise moderately, and stay "
                "up to date with recommended vaccines. Avoid relying on one magic food or supplement.")
    if any(w in msg for w in ["doctor", "hospital", "emergency", "see a doctor"]):
        return ("See a doctor urgently for chest pain, breathing difficulty, confusion, fainting, severe dehydration, "
                "blood in vomit or stool, a stiff neck with fever, symptoms after injury, or fever lasting more than 3 days.")
    if any(w in msg for w in ["hydrate", "hydration", "water", "dehydration"]):
        return ("For hydration, sip water regularly and use oral rehydration solution during vomiting, diarrhea, "
                "heavy sweating, or fever. Seek medical care if you cannot keep fluids down or pass very little urine.")
    if any(w in msg for w in ["sleep", "rest", "tired", "fatigue"]):
        return ("Aim for 7-9 hours of quality sleep per night. Maintain a consistent sleep schedule "
                "and limit screen time before bed. Chronic fatigue should be evaluated by a doctor.")
    if any(w in msg for w in ["exercise", "workout", "physical"]):
        return ("Regular moderate exercise (150 min/week) strengthens the immune system, "
                "improves mood, and reduces disease risk. Start slowly and consult a doctor "
                "before starting intense exercise if you have a chronic condition.")

    return ("I'm here to help with general health questions. For accurate medical advice "
            "specific to your condition, please consult a qualified healthcare professional.")


if __name__ == "__main__":
    result = get_suggestions("Flu", ["fever", "cough", "headache"])
    print(result)
    print(get_chatbot_response("What should I do for a fever?"))
