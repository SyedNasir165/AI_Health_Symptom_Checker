"""
report_generator.py
-------------------
Generates a PDF health report using ReportLab.
Report includes: patient info, symptoms, prediction results,
medical guidance, and embedded charts.
"""

import os
import io
from datetime import datetime

from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import cm
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer,
    Table, TableStyle, HRFlowable, Image as RLImage,
)
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_RIGHT

REPORTS_DIR = os.path.join(os.path.dirname(__file__), "reports")
CHART_DIR   = os.path.join(os.path.dirname(__file__), "static", "charts")
os.makedirs(REPORTS_DIR, exist_ok=True)

# ── Colour constants ───────────────────────────────────────────────────────────
BRAND_BLUE   = colors.HexColor("#2563EB")
BRAND_DARK   = colors.HexColor("#1E3A5F")
BRAND_LIGHT  = colors.HexColor("#EFF6FF")
BRAND_GREEN  = colors.HexColor("#059669")
BRAND_RED    = colors.HexColor("#DC2626")
GREY_MID     = colors.HexColor("#6B7280")
GREY_LIGHT   = colors.HexColor("#F3F4F6")
WHITE        = colors.white


def _styles():
    base = getSampleStyleSheet()
    custom = {
        "title": ParagraphStyle(
            "title", parent=base["Heading1"],
            fontSize=22, textColor=WHITE,
            alignment=TA_CENTER, spaceAfter=4,
        ),
        "subtitle": ParagraphStyle(
            "subtitle", parent=base["Normal"],
            fontSize=11, textColor=WHITE,
            alignment=TA_CENTER, spaceAfter=0,
        ),
        "section": ParagraphStyle(
            "section", parent=base["Heading2"],
            fontSize=13, textColor=BRAND_DARK,
            spaceBefore=14, spaceAfter=6,
        ),
        "body": ParagraphStyle(
            "body", parent=base["Normal"],
            fontSize=10, textColor=colors.black,
            leading=15, spaceAfter=4,
        ),
        "suggestion": ParagraphStyle(
            "suggestion", parent=base["Normal"],
            fontSize=10, textColor=colors.black,
            leading=16, leftIndent=12, spaceAfter=3,
        ),
        "footer": ParagraphStyle(
            "footer", parent=base["Normal"],
            fontSize=8, textColor=GREY_MID,
            alignment=TA_CENTER,
        ),
    }
    return custom


def generate_report(
    username: str,
    symptoms_input: str,
    prediction: dict,
    suggestions: list[str],
    report_filename: str = "health_report.pdf",
) -> str:
    """
    Generate and save a PDF health report.

    Parameters
    ----------
    username       : patient / user name
    symptoms_input : raw symptom string from user
    prediction     : dict from symptom_checker.predict()
    suggestions    : list of suggestion strings from ai_suggestions
    report_filename: filename (saved inside reports/)

    Returns
    -------
    Absolute path to the saved PDF.
    """
    report_path = os.path.join(REPORTS_DIR, report_filename)
    styles = _styles()

    doc = SimpleDocTemplate(
        report_path,
        pagesize=A4,
        leftMargin=2*cm, rightMargin=2*cm,
        topMargin=2*cm, bottomMargin=2.5*cm,
    )

    story = []

    # ── Header banner ──────────────────────────────────────────────────────────
    header_data = [[
        Paragraph("AI Health Symptom Checker", styles["title"]),
    ], [
        Paragraph("Automated Health Analysis Report", styles["subtitle"]),
    ]]
    header_table = Table(header_data, colWidths=[17*cm])
    header_table.setStyle(TableStyle([
        ("BACKGROUND", (0,0), (-1,-1), BRAND_BLUE),
        ("ROUNDEDCORNERS", [6]),
        ("TOPPADDING",    (0,0), (-1,-1), 14),
        ("BOTTOMPADDING", (0,0), (-1,-1), 14),
    ]))
    story.append(header_table)
    story.append(Spacer(1, 0.5*cm))

    # ── Patient info ──────────────────────────────────────────────────────────
    now = datetime.now()
    info_data = [
        ["Patient / User", username or "—"],
        ["Report Date",    now.strftime("%d %B %Y")],
        ["Report Time",    now.strftime("%I:%M %p")],
        ["Symptoms Entered", symptoms_input],
    ]
    info_table = Table(info_data, colWidths=[5*cm, 12*cm])
    info_table.setStyle(TableStyle([
        ("BACKGROUND",   (0,0), (0,-1), BRAND_LIGHT),
        ("TEXTCOLOR",    (0,0), (0,-1), BRAND_DARK),
        ("FONTNAME",     (0,0), (0,-1), "Helvetica-Bold"),
        ("FONTSIZE",     (0,0), (-1,-1), 10),
        ("ROWBACKGROUNDS",(0,0),(-1,-1), [GREY_LIGHT, WHITE]),
        ("GRID",         (0,0), (-1,-1), 0.4, colors.HexColor("#D1D5DB")),
        ("TOPPADDING",   (0,0), (-1,-1), 7),
        ("BOTTOMPADDING",(0,0), (-1,-1), 7),
        ("LEFTPADDING",  (0,0), (-1,-1), 8),
    ]))
    story.append(info_table)
    story.append(Spacer(1, 0.4*cm))
    story.append(HRFlowable(width="100%", thickness=1, color=colors.HexColor("#E5E7EB")))

    # ── Prediction result ─────────────────────────────────────────────────────
    story.append(Paragraph("🩺 Prediction Result", styles["section"]))

    disease    = prediction.get("disease", "Unknown")
    confidence = prediction.get("confidence", 0)
    matched    = prediction.get("matched_symptoms", [])

    # Colour-code confidence
    conf_color = BRAND_GREEN if confidence >= 70 else (
        colors.HexColor("#F59E0B") if confidence >= 40 else BRAND_RED
    )

    pred_data = [
        ["Predicted Disease",   disease],
        ["Confidence Score",    f"{confidence}%"],
        ["Recognised Symptoms", ", ".join(matched) if matched else symptoms_input],
    ]
    pred_table = Table(pred_data, colWidths=[5*cm, 12*cm])
    pred_table.setStyle(TableStyle([
        ("BACKGROUND",  (0,0), (0,-1), BRAND_LIGHT),
        ("TEXTCOLOR",   (0,0), (0,-1), BRAND_DARK),
        ("FONTNAME",    (0,0), (0,-1), "Helvetica-Bold"),
        ("FONTSIZE",    (0,0), (-1,-1), 10),
        ("ROWBACKGROUNDS",(0,0),(-1,-1), [WHITE, GREY_LIGHT, WHITE]),
        ("GRID",        (0,0), (-1,-1), 0.4, colors.HexColor("#D1D5DB")),
        ("TOPPADDING",  (0,0), (-1,-1), 8),
        ("BOTTOMPADDING",(0,0),(-1,-1), 8),
        ("LEFTPADDING", (0,0), (-1,-1), 8),
        # Highlight confidence value
        ("TEXTCOLOR",   (1,1), (1,1), conf_color),
        ("FONTNAME",    (1,1), (1,1), "Helvetica-Bold"),
    ]))
    story.append(pred_table)

    if prediction.get("uncertainty_note"):
        story.append(Spacer(1, 0.2*cm))
        story.append(Paragraph(prediction["uncertainty_note"], styles["body"]))

    # Top predictions table
    top = prediction.get("top_predictions", [])
    if top:
        story.append(Spacer(1, 0.3*cm))
        story.append(Paragraph("Alternative Diagnoses", styles["body"]))
        alt_data = [["Disease", "Confidence (%)"]] + [
            [p["disease"], f"{p['probability']}%"] for p in top
        ]
        alt_table = Table(alt_data, colWidths=[10*cm, 7*cm])
        alt_table.setStyle(TableStyle([
            ("BACKGROUND",   (0,0), (-1,0), BRAND_DARK),
            ("TEXTCOLOR",    (0,0), (-1,0), WHITE),
            ("FONTNAME",     (0,0), (-1,0), "Helvetica-Bold"),
            ("FONTSIZE",     (0,0), (-1,-1), 10),
            ("ROWBACKGROUNDS",(0,1),(-1,-1), [WHITE, GREY_LIGHT]),
            ("GRID",         (0,0), (-1,-1), 0.4, colors.HexColor("#D1D5DB")),
            ("TOPPADDING",   (0,0), (-1,-1), 7),
            ("BOTTOMPADDING",(0,0),(-1,-1), 7),
            ("LEFTPADDING",  (0,0), (-1,-1), 8),
            ("ALIGN",        (1,0), (1,-1), "CENTER"),
        ]))
        story.append(alt_table)

    story.append(Spacer(1, 0.3*cm))
    story.append(HRFlowable(width="100%", thickness=1, color=colors.HexColor("#E5E7EB")))

    # ── Medical guidance ──────────────────────────────────────────────────────
    story.append(Paragraph("💡 Medical Guidance", styles["section"]))
    for i, sug in enumerate(suggestions, 1):
        story.append(Paragraph(f"{i}.  {sug}", styles["suggestion"]))

    story.append(Spacer(1, 0.3*cm))
    story.append(HRFlowable(width="100%", thickness=1, color=colors.HexColor("#E5E7EB")))

    # ── Charts ────────────────────────────────────────────────────────────────
    story.append(Paragraph("📊 Data Visualisations", styles["section"]))

    chart_files = {
        "Prediction Confidence":   "prediction_confidence.png",
        "Disease Frequency":       "disease_frequency.png",
        "Top Symptom Frequency":   "symptom_frequency.png",
    }

    for caption, fname in chart_files.items():
        fpath = os.path.join(CHART_DIR, fname)
        if os.path.exists(fpath):
            story.append(Paragraph(caption, styles["body"]))
            try:
                img = RLImage(fpath, width=15*cm, height=7*cm)
                story.append(img)
                story.append(Spacer(1, 0.4*cm))
            except Exception:
                story.append(Paragraph(f"[Chart: {caption}]", styles["body"]))

    # ── Disclaimer ────────────────────────────────────────────────────────────
    story.append(Spacer(1, 0.5*cm))
    disclaimer = (
        "<b>⚠ Disclaimer:</b> This report is generated by an AI system for informational "
        "purposes only. It is <b>not</b> a substitute for professional medical advice, "
        "diagnosis, or treatment. Always consult a qualified healthcare professional."
    )
    story.append(Paragraph(disclaimer, ParagraphStyle(
        "disc", parent=getSampleStyleSheet()["Normal"],
        fontSize=9, textColor=GREY_MID, leading=14,
        backColor=colors.HexColor("#FEF9C3"),
        leftIndent=8, rightIndent=8,
        borderPad=8,
    )))

    story.append(Spacer(1, 0.5*cm))
    story.append(Paragraph(
        f"Generated by AI Health Symptom Checker · {now.strftime('%d %B %Y, %I:%M %p')}",
        styles["footer"]
    ))

    # ── Build PDF ─────────────────────────────────────────────────────────────
    doc.build(story)
    return report_path


if __name__ == "__main__":
    # Quick smoke test
    pred = {
        "disease": "Flu",
        "confidence": 88.5,
        "matched_symptoms": ["fever", "cough", "headache"],
        "top_predictions": [
            {"disease": "Flu", "probability": 88.5},
            {"disease": "Common Cold", "probability": 8.2},
        ],
    }
    path = generate_report(
        username="Test User",
        symptoms_input="fever, cough, headache",
        prediction=pred,
        suggestions=[
            "Rest and stay hydrated.",
            "Take paracetamol for fever.",
            "Consult a doctor if symptoms worsen.",
        ],
    )
    print(f"Report saved: {path}")
