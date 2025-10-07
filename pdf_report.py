import io
import streamlit as st
import pandas as pd
import pickle
from deep_translator import GoogleTranslator
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib import colors
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfbase import pdfmetrics
from reportlab.lib.units import cm
import matplotlib.pyplot as plt
import numpy as np

# ----------------------------
# Load Model, Scaler, and Encoders
# ----------------------------
model = pickle.load(open("models/crop_model.pkl", "rb"))
scaler = pickle.load(open("models/scaler.pkl", "rb"))
encoders = pickle.load(open("models/encoders.pkl", "rb"))
crop_encoder = pickle.load(open("models/crop_encoder.pkl", "rb"))

# ----------------------------
# Language Selector
# ----------------------------
st.sidebar.title("🌐 Language Settings")
language_map = {
    "English": "en",
    "Hindi (हिन्दी)": "hi",
    "Marathi (मराठी)": "mr",
    "Bengali (বাংলা)": "bn",
    "Tamil (தமிழ்)": "ta",
    "Telugu (తెలుగు)": "te",
    "Gujarati (ગુજરાતી)": "gu",
    "Kannada (ಕನ್ನಡ)": "kn",
    "Malayalam (മലയാളം)": "ml",
    "Punjabi (ਪੰਜਾਬੀ)": "pa",
    "Urdu (اردو)": "ur"
}
selected_lang = st.sidebar.selectbox("Select your language:", list(language_map.keys()))
target_lang = language_map[selected_lang]

# ----------------------------
# Translation Helper
# ----------------------------
def t(text: str):
    if target_lang == "en":
        return text
    try:
        return GoogleTranslator(source='auto', target=target_lang).translate(text)
    except Exception:
        return text

def t_list(options):
    if target_lang == "en":
        return options
    try:
        return [GoogleTranslator(source='auto', target=target_lang).translate(opt) for opt in options]
    except Exception:
        return options

# ----------------------------
# Translatable Labels
# ----------------------------
labels = {
    "title": "🌱 Crop Recommendation System",
    "desc": "Fill in your farm details to get crop recommendations.",
    "crop_year": "Crop Year",
    "season": "Season",
    "state": "State",
    "area": "Area (in hectares)",
    "production": "Production (tonnes)",
    "rainfall": "Annual Rainfall (mm)",
    "fertilizer": "Fertilizer Used (kg)",
    "pesticide": "Pesticide Used (kg)",
    "yield": "Yield (tonnes/hectare)",
    "submit": "🌾 Recommend Crop",
    "result": "✅ Recommended Crops:",
    "report": "Crop Recommendation Report",
    "feature": "Feature",
    "value": "Value",
    "download": "⬇ Download Report",
    "confidence": "Prediction Confidence (%)",
    "suggestions": "Suggested Practices"
}

# ----------------------------
# Streamlit UI
# ----------------------------
st.title(t(labels["title"]))
st.markdown(t(labels["desc"]))

# Dynamic dropdowns
season_options = list(encoders["Season"].classes_) if "Season" in encoders else ["Kharif", "Rabi", "Whole Year"]
state_options = list(encoders["State"].classes_) if "State" in encoders else ["Assam"]

translated_seasons = t_list(season_options)
translated_states = t_list(state_options)

# ----------------------------
# Farmer Input Form
# ----------------------------
with st.form("farmer_form"):
    crop_year = st.number_input(t(labels["crop_year"]), min_value=1980, max_value=2035, value=2025)
    season = st.selectbox(t(labels["season"]), translated_seasons)
    state = st.selectbox(t(labels["state"]), translated_states)
    area = st.number_input(t(labels["area"]), min_value=0.0, value=100.0)
    production = st.number_input(t(labels["production"]), min_value=0.0, value=500.0)
    rainfall = st.number_input(t(labels["rainfall"]), min_value=0.0, value=1000.0)
    fertilizer = st.number_input(t(labels["fertilizer"]), min_value=0.0, value=1000.0)
    pesticide = st.number_input(t(labels["pesticide"]), min_value=0.0, value=50.0)
    yield_value = st.number_input(t(labels["yield"]), min_value=0.0, value=2.5)
    submitted = st.form_submit_button(t(labels["submit"]))

# ----------------------------
# Helper: Dynamic Feature Suggestions
# ----------------------------
def generate_suggestions(farmer_input, predicted_yield):
    fert_sugg = f"{farmer_input['Fertilizer']*0.9:.0f}-{farmer_input['Fertilizer']*1.1:.0f} kg/ha"
    water_sugg = f"{max(500, farmer_input['Annual_Rainfall']*0.5):.0f} mm/year"
    yield_sugg = f"{predicted_yield*0.9:.2f} – {predicted_yield*1.1:.2f} t/ha"
    return f"Fertilizer: {fert_sugg}\nWater: {water_sugg}\nExpected Yield: {yield_sugg}"

# ----------------------------
# Prediction and Report
# ----------------------------
if submitted:
    # Reverse translation for encoding
    reverse_season = dict(zip(translated_seasons, season_options))
    reverse_state = dict(zip(translated_states, state_options))
    season_eng = reverse_season.get(season, season)
    state_eng = reverse_state.get(state, state)

    farmer_raw = pd.DataFrame([[crop_year, season_eng, state_eng, area, production,
                                rainfall, fertilizer, pesticide, yield_value]],
                              columns=['Crop_Year', 'Season', 'State', 'Area', 'Production',
                                       'Annual_Rainfall', 'Fertilizer', 'Pesticide', 'Yield'])
    # Encode categorical columns
    farmer_data = farmer_raw.copy()
    for col in ["Season", "State"]:
        if col in encoders:
            farmer_data[col] = encoders[col].transform(farmer_data[col])

    farmer_scaled = scaler.transform(farmer_data)
    
    # Predict top 3 crops with confidence
    if hasattr(model, "predict_proba"):
        prob = model.predict_proba(farmer_scaled)[0]
        top_idx = np.argsort(prob)[-3:][::-1]  # Top 3
        crop_predictions = crop_encoder.inverse_transform(top_idx)
        crop_confidences = prob[top_idx]*100
    else:
        y_pred = model.predict(farmer_scaled)
        crop_predictions = crop_encoder.inverse_transform(y_pred)
        crop_confidences = [100.0]*len(crop_predictions)
    # ----------------------------
    # Translate all predicted crops
    # ----------------------------
    translated_crops = [t(c) for c in crop_predictions]

    # Display on Streamlit form
    st.success(t(labels['result']))
    for crop, conf in zip(translated_crops, crop_confidences):
        st.info(f"{crop}")
        # st.info(f"{crop} — {t(labels['confidence'])}: {conf:.2f}%")

    # # Multiple Crop Suggestions with confidence
    # for crop, conf in zip(translated_crops, crop_confidences):
    #     predicted_yield = yield_value  # Replace with actual crop-specific yield if available
    #     suggestions_text = generate_suggestions({
    #         "Fertilizer": fertilizer,
    #         "Annual_Rainfall": rainfall,
    #         "Yield": yield_value
    #     }, predicted_yield)
        
    #     st.info(f"{crop} — {t(labels['confidence'])}: {conf:.2f}%")
    #     st.text(suggestions_text)

    # ----------------------------
    # PDF Generation
    # ----------------------------
    pdfmetrics.registerFont(TTFont('NotoSans', 'fonts/NotoSans-Regular.ttf'))
    unicode_style = ParagraphStyle(name='UnicodeStyle', fontName='NotoSans', fontSize=12, leading=15)
    unicode_bold = ParagraphStyle(name='UnicodeBold', fontName='NotoSans', fontSize=14, leading=18,
                                alignment=1, spaceAfter=10, fontWeight='bold')

    buffer = io.BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=A4)
    flow = []

    # Title (in English)
    flow.append(Paragraph("Crop Recommendation Report", unicode_bold))
    flow.append(Spacer(1, 12))

    # Farmer Table (in English)
    farmer_table = [
        [Paragraph("<b>Feature</b>", unicode_style),
        Paragraph("<b>Value</b>", unicode_style)]
    ]
    for col, val in zip(farmer_raw.columns, farmer_raw.iloc[0]):
        val_str = f"{val:.2f}" if isinstance(val, float) else str(val)
        farmer_table.append([Paragraph(col, unicode_style), Paragraph(val_str, unicode_style)])

    table = Table(farmer_table, colWidths=[8*cm, 8*cm], hAlign='CENTER')
    table.setStyle(TableStyle([
        ("GRID", (0, 0), (-1, -1), 0.5, colors.black),
        ("BACKGROUND", (0, 0), (-1, 0), colors.lightblue),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.whitesmoke),
        ("FONTNAME", (0, 0), (-1, -1), "NotoSans"),
        ("ALIGN", (0, 0), (-1, -1), "CENTER"),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.whitesmoke, colors.lightgrey])
    ]))
    flow.append(table)
    flow.append(Spacer(1, 12))

    # Multiple Crop Suggestions (English only)
    for crop, conf in zip(crop_predictions, crop_confidences):
        predicted_yield = yield_value
        suggestions_text = generate_suggestions({
            "Fertilizer": fertilizer,
            "Annual_Rainfall": rainfall,
            "Yield": yield_value
        }, predicted_yield)
        flow.append(Paragraph(f"<b>{crop}</b> — Prediction Confidence: {conf:.2f}%", unicode_style))
        flow.append(Paragraph(suggestions_text.replace("\n", "<br />"), unicode_style))
        flow.append(Spacer(1, 12))

    # Build PDF
    doc.build(flow)

    # Download Button
    st.download_button(
        "⬇ Download Report",
        data=buffer.getvalue(),
        file_name="Crop_Recommendation_Report.pdf",
        mime="application/pdf"
    )

