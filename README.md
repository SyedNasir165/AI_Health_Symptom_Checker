# AI Health Symptom Checker

An AI-powered web application that analyses user-entered symptoms and predicts
possible diseases using Machine Learning, with AI-generated health recommendations,
data visualisations, and downloadable PDF reports.

---

## Technologies Used

| Layer          | Technology |
|----------------|------------|
| Backend        | Python 3.10+, Flask |
| ML             | scikit-learn (RandomForestClassifier) |
| AI / NLP       | Hugging Face Transformers (flan-t5-small) |
| Dataset        | Hugging Face — `Astha2001/Medical-Symptom-Disease-Dataset` |
| Data Science   | Pandas, NumPy |
| Visualisation  | Matplotlib, Seaborn |
| PDF Reports    | ReportLab |
| Database       | SQLite |
| Frontend       | HTML5, CSS3, JavaScript (Web Speech API) |

---

## Dataset

**Hugging Face dataset:** `Astha2001/Medical-Symptom-Disease-Dataset`

The application automatically downloads this dataset on first run using the
`datasets` library. If the download fails (no internet), a built-in fallback
dataset covering 15+ diseases is used automatically.

---

## Project Structure

```
AI_Health_Symptom_Checker/
├── app.py                 # Flask web application (all routes)
├── data_loader.py         # Hugging Face dataset loader + preprocessing
├── model_training.py      # ML model training script
├── symptom_checker.py     # Prediction logic
├── ai_suggestions.py      # Hugging Face AI + rule-based suggestions
├── visualizations.py      # Matplotlib/Seaborn chart generation
├── report_generator.py    # ReportLab PDF generation
├── requirements.txt
├── README.md
├── models/
│   ├── disease_model.pkl  # Trained RandomForest model (auto-generated)
│   └── model_meta.pkl     # Feature names + label encoder
├── templates/
│   ├── index.html
│   ├── login.html
│   ├── register.html
│   ├── dashboard.html
│   ├── chatbot.html
│   └── report.html
├── static/
│   ├── style.css
│   ├── script.js
│   └── charts/            # Auto-generated chart images
├── database/
│   └── health.db          # SQLite database (auto-created)
└── reports/               # PDF reports saved here
```

---

## Installation

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

> **Note:** `torch` is a large package (~700 MB). If you want to skip the
> Hugging Face AI pipeline and use only the rule-based fallback, you can
> remove `torch` and `transformers` from `requirements.txt`.

### 2. (Optional) Pre-train the model

The model is automatically trained on first run. To train it explicitly:

```bash
python model_training.py
```

---

## Running the Application

```bash
python app.py
```

Open your browser at: **http://127.0.0.1:5000**

The model trains and charts generate automatically in the background on first run.

---

## Application Flow

```
Register / Login
      ↓
  Dashboard
      ↓
  Enter symptoms (text or voice)
      ↓
  ML prediction (RandomForest)
      ↓
  AI suggestions (Hugging Face / rule-based)
      ↓
  View charts + full report
      ↓
  Download PDF
      ↓
  Ask AI chatbot
      ↓
  Logout
```

---

## Features

- **ML Disease Prediction** — RandomForestClassifier trained on real symptom data
- **Confidence Scores** — Probability for top 5 possible diseases
- **Voice Input** — Speak symptoms using the browser's Web Speech API
- **AI Suggestions** — Hugging Face `flan-t5-small` model + rule-based fallback
- **AI Chatbot** — Health Q&A chatbot powered by the same HF pipeline
- **Data Visualisations** — Bar charts and heatmap using Matplotlib & Seaborn
- **PDF Reports** — Downloadable patient reports via ReportLab
- **User Auth** — Register/login/logout with hashed passwords (SQLite)
- **Dark Mode** — Toggle between light and dark themes
- **Prediction History** — Last 5 analyses shown on dashboard

---

## Disclaimer

This application is built for **educational and demonstration purposes only**.
It is **not** a medical device and should not be used as a substitute for
professional medical advice, diagnosis, or treatment.
