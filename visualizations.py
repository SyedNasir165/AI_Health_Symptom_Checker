"""
visualizations.py
-----------------
Generates charts from the symptom dataset and prediction results.
Charts are saved to static/charts/ and served by Flask.
"""

import os
import pickle
import numpy as np

BASE_DIR = os.path.dirname(__file__)
CACHE_DIR = os.path.join(BASE_DIR, ".cache")
os.makedirs(os.path.join(CACHE_DIR, "matplotlib"), exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", os.path.join(CACHE_DIR, "matplotlib"))

import matplotlib
matplotlib.use("Agg")          # non-interactive backend for server use
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

CHART_DIR = os.path.join(BASE_DIR, "static", "charts")
MODEL_DIR  = os.path.join(BASE_DIR, "models")
META_PATH  = os.path.join(MODEL_DIR, "model_meta.pkl")

os.makedirs(CHART_DIR, exist_ok=True)

# ── colour palette (professional, non-garish) ─────────────────────────────────
PALETTE = [
    "#2563EB","#059669","#D97706","#DC2626","#7C3AED",
    "#0891B2","#BE185D","#4D7C0F","#B45309","#1D4ED8",
]
sns.set_theme(style="whitegrid", font="DejaVu Sans")


def _load_meta():
    if not os.path.exists(META_PATH):
        return None
    with open(META_PATH, "rb") as f:
        return pickle.load(f)


def _load_dataframe():
    """Load long-form symptom dataframe from data_loader."""
    from data_loader import load_dataset_as_dataframe
    return load_dataset_as_dataframe()


# ── Chart 1: Disease frequency bar chart ──────────────────────────────────────
def plot_disease_frequency(df: pd.DataFrame | None = None) -> str:
    if df is None:
        df = _load_dataframe()

    disease_counts = df["Disease"].value_counts().head(15)
    fig, ax = plt.subplots(figsize=(11, 6))
    bars = ax.bar(disease_counts.index, disease_counts.values,
                  color=PALETTE[:len(disease_counts)], edgecolor="white", linewidth=0.6)

    ax.set_title("Top 15 Disease Frequency in Dataset", fontsize=15, fontweight="bold", pad=14)
    ax.set_xlabel("Disease", fontsize=11)
    ax.set_ylabel("Symptom Record Count", fontsize=11)
    ax.tick_params(axis="x", rotation=40, labelsize=9)
    ax.bar_label(bars, fmt="%d", fontsize=8, padding=3)
    fig.tight_layout()

    path = os.path.join(CHART_DIR, "disease_frequency.png")
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    return "charts/disease_frequency.png"


# ── Chart 2: Top symptom frequency ────────────────────────────────────────────
def plot_symptom_frequency(df: pd.DataFrame | None = None) -> str:
    if df is None:
        df = _load_dataframe()

    symptom_counts = df["Symptom"].value_counts().head(20)
    fig, ax = plt.subplots(figsize=(11, 6))
    sns.barplot(x=symptom_counts.values, y=symptom_counts.index,
                palette="Blues_r", ax=ax)

    ax.set_title("Top 20 Most Common Symptoms", fontsize=15, fontweight="bold", pad=14)
    ax.set_xlabel("Frequency", fontsize=11)
    ax.set_ylabel("Symptom", fontsize=11)
    fig.tight_layout()

    path = os.path.join(CHART_DIR, "symptom_frequency.png")
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    return "charts/symptom_frequency.png"


# ── Chart 3: Symptom–disease heatmap ──────────────────────────────────────────
def plot_heatmap(df: pd.DataFrame | None = None) -> str:
    if df is None:
        df = _load_dataframe()

    # Pivot: disease vs symptom (take top diseases and top symptoms)
    top_diseases = df["Disease"].value_counts().head(12).index.tolist()
    top_symptoms = df["Symptom"].value_counts().head(15).index.tolist()

    sub = df[df["Disease"].isin(top_diseases) & df["Symptom"].isin(top_symptoms)]
    sub = sub.copy()
    sub["value"] = 1
    pivot = sub.pivot_table(index="Disease", columns="Symptom",
                            values="value", aggfunc="max").fillna(0)
    # keep only columns that exist
    pivot = pivot[[c for c in top_symptoms if c in pivot.columns]]

    fig, ax = plt.subplots(figsize=(14, 7))
    sns.heatmap(pivot, annot=True, fmt=".0f", cmap="Blues",
                linewidths=0.4, linecolor="#e5e7eb", ax=ax,
                cbar_kws={"shrink": 0.7})
    ax.set_title("Disease–Symptom Correlation Heatmap",
                 fontsize=15, fontweight="bold", pad=14)
    ax.set_xlabel("Symptom", fontsize=10)
    ax.set_ylabel("Disease",  fontsize=10)
    ax.tick_params(axis="x", rotation=45, labelsize=8)
    ax.tick_params(axis="y", rotation=0,  labelsize=8)
    fig.tight_layout()

    path = os.path.join(CHART_DIR, "symptom_heatmap.png")
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    return "charts/symptom_heatmap.png"


# ── Chart 4: Prediction confidence bar chart (per-user prediction) ────────────
def plot_prediction_confidence(top_predictions: list) -> str:
    """
    top_predictions: list of dicts with 'disease' and 'probability' keys.
    """
    diseases = [p["disease"] for p in top_predictions]
    probs    = [p["probability"] for p in top_predictions]

    fig, ax = plt.subplots(figsize=(8, 4))
    bars = ax.barh(diseases[::-1], probs[::-1],
                   color=PALETTE[:len(diseases)], edgecolor="white")

    ax.set_title("Prediction Confidence Scores", fontsize=13, fontweight="bold", pad=10)
    ax.set_xlabel("Confidence (%)", fontsize=10)
    ax.set_xlim(0, 105)
    ax.bar_label(bars, fmt="%.1f%%", fontsize=9, padding=4)
    fig.tight_layout()

    path = os.path.join(CHART_DIR, "prediction_confidence.png")
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    return "charts/prediction_confidence.png"


# ── Generate all static charts at startup ─────────────────────────────────────
def generate_all_charts():
    """Called once at startup to pre-generate static charts."""
    try:
        df = _load_dataframe()
        plot_disease_frequency(df)
        plot_symptom_frequency(df)
        plot_heatmap(df)
        print("[visualizations] Static charts generated.")
    except Exception as e:
        print(f"[visualizations] Chart generation failed: {e}")


if __name__ == "__main__":
    generate_all_charts()
    print("Charts saved in static/charts/")
