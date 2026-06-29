"""
data_loader.py
--------------
Loads the Hugging Face medical symptom-disease dataset,
cleans it, and prepares it for ML training.
"""

import pandas as pd
import numpy as np
import os
import pickle

BASE_DIR = os.path.dirname(__file__)
CACHE_DIR = os.path.join(BASE_DIR, ".cache", "huggingface")
os.makedirs(CACHE_DIR, exist_ok=True)
os.environ.setdefault("HF_HOME", CACHE_DIR)
os.environ.setdefault("HF_DATASETS_CACHE", os.path.join(CACHE_DIR, "datasets"))
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

# ---------- helpers ----------

def _build_fallback_df():
    """
    Compact built-in dataset used when Hugging Face cannot be reached.
    Covers 15 common conditions with distinct symptom profiles.
    """
    rows = [
        # disease, symptom_1, symptom_2, symptom_3, symptom_4, symptom_5
        ("Flu","fever","cough","headache","fatigue","body_ache"),
        ("Flu","fever","sore_throat","runny_nose","chills","fatigue"),
        ("Flu","high_fever","muscle_pain","cough","headache","weakness"),
        ("Flu","fever","congestion","sneezing","fatigue","body_ache"),
        ("Common Cold","runny_nose","sneezing","sore_throat","mild_fever","congestion"),
        ("Common Cold","congestion","cough","sore_throat","headache","fatigue"),
        ("Common Cold","sneezing","runny_nose","mild_fever","cough","watery_eyes"),
        ("Common Cold","sore_throat","congestion","mild_cough","sneezing","fatigue"),
        ("Dengue","high_fever","severe_headache","joint_pain","rash","nausea"),
        ("Dengue","fever","eye_pain","muscle_pain","rash","vomiting"),
        ("Dengue","high_fever","joint_pain","headache","nausea","fatigue"),
        ("Dengue","fever","rash","body_ache","vomiting","low_platelet"),
        ("Malaria","chills","fever","sweating","headache","nausea"),
        ("Malaria","high_fever","chills","vomiting","fatigue","joint_pain"),
        ("Malaria","fever","sweating","muscle_pain","headache","diarrhea"),
        ("Typhoid","prolonged_fever","abdominal_pain","weakness","headache","loss_of_appetite"),
        ("Typhoid","high_fever","nausea","abdominal_pain","constipation","rash"),
        ("Typhoid","fever","diarrhea","weakness","headache","abdominal_pain"),
        ("Pneumonia","chest_pain","cough","fever","difficulty_breathing","fatigue"),
        ("Pneumonia","high_fever","productive_cough","chest_pain","shortness_of_breath","chills"),
        ("Pneumonia","fever","cough","rapid_breathing","chest_pain","fatigue"),
        ("COVID-19","fever","dry_cough","fatigue","loss_of_taste","loss_of_smell"),
        ("COVID-19","fever","cough","shortness_of_breath","fatigue","body_ache"),
        ("COVID-19","dry_cough","loss_of_taste","loss_of_smell","fever","headache"),
        ("COVID-19","fever","sore_throat","cough","fatigue","difficulty_breathing"),
        ("Diabetes","frequent_urination","excessive_thirst","fatigue","blurred_vision","slow_healing"),
        ("Diabetes","weight_loss","fatigue","frequent_urination","increased_hunger","blurred_vision"),
        ("Diabetes","excessive_thirst","frequent_urination","tingling","fatigue","numbness"),
        ("Hypertension","headache","dizziness","nosebleed","shortness_of_breath","chest_pain"),
        ("Hypertension","severe_headache","vision_problems","dizziness","chest_pain","fatigue"),
        ("Hypertension","headache","blurred_vision","dizziness","nausea","fatigue"),
        ("Asthma","wheezing","shortness_of_breath","chest_tightness","cough","difficulty_breathing"),
        ("Asthma","breathlessness","wheezing","chest_tightness","cough","fatigue"),
        ("Asthma","shortness_of_breath","wheezing","cough","chest_pain","anxiety"),
        ("Arthritis","joint_pain","stiffness","swelling","reduced_mobility","fatigue"),
        ("Arthritis","knee_pain","swelling","stiffness","joint_pain","warmth"),
        ("Arthritis","joint_pain","morning_stiffness","swelling","fatigue","reduced_range"),
        ("Migraine","severe_headache","nausea","vomiting","light_sensitivity","vision_disturbance"),
        ("Migraine","throbbing_headache","nausea","light_sensitivity","sound_sensitivity","fatigue"),
        ("Migraine","severe_headache","vomiting","aura","light_sensitivity","neck_stiffness"),
        ("Gastroenteritis","nausea","vomiting","diarrhea","abdominal_cramps","fever"),
        ("Gastroenteritis","stomach_pain","nausea","vomiting","diarrhea","dehydration"),
        ("Gastroenteritis","diarrhea","abdominal_pain","nausea","fever","fatigue"),
        ("Urinary Tract Infection","burning_urination","frequent_urination","cloudy_urine","pelvic_pain","fever"),
        ("Urinary Tract Infection","painful_urination","frequent_urge","lower_back_pain","fever","nausea"),
        ("Urinary Tract Infection","burning_urination","pelvic_pain","bloody_urine","fever","fatigue"),
        ("Anemia","fatigue","weakness","pale_skin","shortness_of_breath","dizziness"),
        ("Anemia","pale_skin","weakness","cold_hands","brittle_nails","fatigue"),
        ("Anemia","dizziness","fatigue","chest_pain","headache","pale_skin"),
        ("Tuberculosis","persistent_cough","coughing_blood","night_sweats","weight_loss","fever"),
        ("Tuberculosis","chronic_cough","chest_pain","night_sweats","fever","fatigue"),
        ("Tuberculosis","prolonged_cough","weight_loss","fever","night_sweats","weakness"),
        ("Jaundice","yellow_skin","dark_urine","abdominal_pain","fatigue","nausea"),
        ("Jaundice","yellow_eyes","fatigue","nausea","dark_urine","itching"),
        ("Jaundice","yellow_skin","yellow_eyes","fatigue","abdominal_pain","pale_stool"),
        ("Chickenpox","itchy_rash","fever","blisters","headache","fatigue"),
        ("Chickenpox","blister_rash","fever","itching","sore_throat","fatigue"),
        ("Measles","rash","high_fever","cough","runny_nose","red_eyes"),
        ("Measles","fever","rash","cough","conjunctivitis","koplik_spots"),
    ]

    cols = ["disease","symptom_1","symptom_2","symptom_3","symptom_4","symptom_5"]
    df = pd.DataFrame(rows, columns=cols)

    # Melt to long form: disease + symptom per row
    melted = df.melt(id_vars=["disease"], value_vars=cols[1:],
                     var_name="symptom_col", value_name="symptom")
    melted = melted[["disease", "symptom"]].dropna()
    melted.columns = ["Disease", "Symptom"]
    return melted


def load_dataset_as_dataframe():
    """
    Tries to load Astha2001/Medical-Symptom-Disease-Dataset from Hugging Face.
    Falls back to the built-in dataset on failure.
    Returns a long-form DataFrame with columns ['Disease', 'Symptom'].
    """
    try:
        from datasets import load_dataset
        print("[data_loader] Downloading Hugging Face dataset...")
        hf_ds = load_dataset("Astha2001/Medical-Symptom-Disease-Dataset", trust_remote_code=True)
        split = list(hf_ds.keys())[0]
        df = hf_ds[split].to_pandas()
        print(f"[data_loader] Loaded {len(df)} rows from HF ({split} split).")
        df.columns = [c.strip() for c in df.columns]

        # Normalise to ['Disease', 'Symptom'] long-form
        disease_col = next((c for c in df.columns if "disease" in c.lower()), None)
        symptom_col = next((c for c in df.columns if "symptom" in c.lower()), None)

        if disease_col and symptom_col:
            df = df[[disease_col, symptom_col]].rename(
                columns={disease_col: "Disease", symptom_col: "Symptom"}
            )
        else:
            # Wide form: melt all non-disease columns as symptoms
            id_col = df.columns[0]
            sym_cols = [c for c in df.columns if c != id_col]
            df = df.melt(id_vars=[id_col], value_vars=sym_cols,
                         value_name="Symptom").rename(columns={id_col: "Disease"})
            df = df[["Disease", "Symptom"]]

    except Exception as exc:
        print(f"[data_loader] HF load failed ({exc}). Using built-in dataset.")
        df = _build_fallback_df()

    df = _clean(df)
    print(f"[data_loader] Final dataset: {len(df)} rows, {df['Disease'].nunique()} diseases.")
    return df


def _clean(df: pd.DataFrame) -> pd.DataFrame:
    """Clean and normalise the long-form symptom dataframe."""
    df = df.dropna(subset=["Disease", "Symptom"])
    df["Disease"] = df["Disease"].astype(str).str.strip().str.title()
    df["Symptom"] = (
        df["Symptom"].astype(str).str.strip()
        .str.lower()
        .str.replace(r"[^a-z0-9_ ]", "", regex=True)
        .str.replace(" ", "_")
    )
    df = df[df["Symptom"].str.len() > 1]
    df = df.drop_duplicates()
    return df.reset_index(drop=True)


def build_pivot_table(df: pd.DataFrame):
    """
    Converts long-form [Disease, Symptom] into a
    wide-form binary pivot table suitable for ML.
    Also returns the list of all unique symptoms (feature names).
    """
    df["value"] = 1
    pivot = (
        df.pivot_table(index=df.index, columns="Symptom",
                       values="value", aggfunc="max")
        .fillna(0)
        .astype(int)
    )
    pivot["Disease"] = df["Disease"].values
    pivot = pivot.groupby("Disease").max().reset_index()
    # Each row = one disease, each column = symptom presence
    feature_cols = [c for c in pivot.columns if c != "Disease"]
    return pivot, feature_cols


def get_all_symptoms(df: pd.DataFrame):
    """Return sorted list of unique symptom names."""
    return sorted(df["Symptom"].unique().tolist())


def prepare_ml_data(df: pd.DataFrame):
    """
    Build X (symptom feature matrix) and y (disease labels)
    indexed per original row (one symptom per row approach:
    aggregate by grouping diseases and one-hot-encoding symptoms).
    """
    pivot, features = build_pivot_table(df)
    X = pivot[features].values
    y = pivot["Disease"].values
    return X, y, features, pivot["Disease"].tolist()


if __name__ == "__main__":
    df = load_dataset_as_dataframe()
    print(df.head(10))
    X, y, features, labels = prepare_ml_data(df)
    print(f"X shape: {X.shape}, y shape: {y.shape}")
    print(f"Sample diseases: {list(set(labels))[:5]}")
