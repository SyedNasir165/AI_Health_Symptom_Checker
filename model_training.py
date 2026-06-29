"""
model_training.py
-----------------
Trains a RandomForestClassifier on the medical symptom dataset
and saves the model + metadata to the models/ directory.

Run:
    python model_training.py
"""

import os
import pickle
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import accuracy_score, classification_report
from sklearn.preprocessing import LabelEncoder

from data_loader import load_dataset_as_dataframe, get_all_symptoms

MODEL_DIR  = os.path.join(os.path.dirname(__file__), "models")
MODEL_PATH = os.path.join(MODEL_DIR, "disease_model.pkl")
META_PATH  = os.path.join(MODEL_DIR, "model_meta.pkl")

os.makedirs(MODEL_DIR, exist_ok=True)


def build_training_matrix(df: pd.DataFrame, all_symptoms: list):
    """
    For each unique disease, build a binary feature vector
    showing which symptoms are associated with it.
    Returns X (float matrix) and y (disease name array).
    """
    diseases = df["Disease"].unique()
    X_rows, y_rows = [], []

    for disease in diseases:
        symptoms_for_disease = set(df[df["Disease"] == disease]["Symptom"].tolist())
        row = [1 if s in symptoms_for_disease else 0 for s in all_symptoms]
        X_rows.append(row)
        y_rows.append(disease)

    # Augment data with small noise to improve generalisation
    X_aug, y_aug = [], []
    for i, (row, label) in enumerate(zip(X_rows, y_rows)):
        X_aug.append(row)
        y_aug.append(label)
        # Create 4 synthetic variants per disease by randomly dropping symptoms
        for _ in range(4):
            noisy = row[:]
            idxs = [j for j, v in enumerate(noisy) if v == 1]
            drop_n = max(1, len(idxs) // 3)
            drop_idxs = np.random.choice(idxs, size=min(drop_n, len(idxs)), replace=False)
            for d in drop_idxs:
                noisy[d] = 0
            X_aug.append(noisy)
            y_aug.append(label)

    return np.array(X_aug, dtype=float), np.array(y_aug)


def train():
    print("=" * 55)
    print("  AI Health Symptom Checker - Model Training")
    print("=" * 55)

    # 1. Load dataset
    print("\n[1/5] Loading dataset...")
    df = load_dataset_as_dataframe()
    all_symptoms = get_all_symptoms(df)
    print(f"  Unique symptoms : {len(all_symptoms)}")
    print(f"  Unique diseases : {df['Disease'].nunique()}")

    # 2. Build feature matrix
    print("\n[2/5] Building feature matrix...")
    X, y = build_training_matrix(df, all_symptoms)
    print(f"  Matrix shape    : {X.shape}")

    # 3. Encode labels
    le = LabelEncoder()
    y_enc = le.fit_transform(y)

    # 4. Train / test split
    print("\n[3/5] Splitting data (80/20)...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_enc, test_size=0.20, random_state=42, stratify=y_enc
    )

    # 5. Train RandomForest
    print("\n[4/5] Training RandomForestClassifier...")
    clf = RandomForestClassifier(
        n_estimators=200,
        max_depth=None,
        min_samples_split=2,
        random_state=42,
        n_jobs=-1,
    )
    clf.fit(X_train, y_train)

    # 6. Evaluate
    print("\n[5/5] Evaluating...")
    y_pred   = clf.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    print(f"  Test Accuracy   : {accuracy * 100:.2f}%")

    # Cross-validation
    cv_scores = cross_val_score(clf, X, y_enc, cv=5, scoring="accuracy")
    print(f"  CV Accuracy     : {cv_scores.mean() * 100:.2f}% +/- {cv_scores.std() * 100:.2f}%")

    report = classification_report(y_test, y_pred, target_names=le.classes_, zero_division=0)
    print("\nClassification Report:\n")
    print(report)

    # 7. Save model + metadata
    meta = {
        "all_symptoms"    : all_symptoms,
        "disease_symptoms": {
            disease: sorted(df[df["Disease"] == disease]["Symptom"].unique().tolist())
            for disease in sorted(df["Disease"].unique())
        },
        "label_encoder"   : le,
        "accuracy"        : accuracy,
        "cv_mean"         : cv_scores.mean(),
        "cv_std"          : cv_scores.std(),
        "disease_list"    : list(le.classes_),
        "n_features"      : len(all_symptoms),
    }

    with open(MODEL_PATH, "wb") as f:
        pickle.dump(clf, f)
    with open(META_PATH, "wb") as f:
        pickle.dump(meta, f)

    print(f"\n  Model saved -> {MODEL_PATH}")
    print(f"  Meta  saved -> {META_PATH}")
    print("\n  Training complete!")
    return clf, meta


if __name__ == "__main__":
    train()
