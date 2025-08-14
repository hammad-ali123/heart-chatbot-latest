
import json
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from datetime import datetime
from io import BytesIO

# Optional UI niceties
try:
    from streamlit_chat import message
    HAS_ST_CHAT = True
except Exception:
    HAS_ST_CHAT = False

# Optional PDF export
try:
    from reportlab.lib.pagesizes import A4
    from reportlab.pdfgen import canvas
    HAS_PDF = True
except Exception:
    HAS_PDF = False

st.set_page_config(page_title="Heart Disease Risk Chatbot (Research Prototype)", page_icon="❤️", layout="centered")

# -----------------------------
# Load artefacts & configuration
# -----------------------------
@st.cache_resource
def load_artifacts():
    model = joblib.load("model_calibrated.pkl")  # wrapper with scaler + calibrated classifier
    with open("feature_names.json") as f:
        feature_names = json.load(f)
    with open("thresholds.json") as f:
        thresholds = json.load(f)["risk"]
    with open("conversation.json") as f:
        cfg = json.load(f)
    return model, feature_names, thresholds, cfg

model, FEATURE_NAMES, THRESH, CFG = load_artifacts()

# -----------------------------
# Helpers
# -----------------------------
def init_state():
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []  # list of (role, text)
    if "answers" not in st.session_state:
        st.session_state.answers = {}
    if "current_idx" not in st.session_state:
        st.session_state.current_idx = 0
    if "log_rows" not in st.session_state:
        st.session_state.log_rows = []  # list of dicts for CSV log
    if "completed" not in st.session_state:
        st.session_state.completed = False

def add_bot(text):
    st.session_state.chat_history.append(("bot", text))

def add_user(text):
    st.session_state.chat_history.append(("user", text))

def render_chat():
    if HAS_ST_CHAT:
        for role, text in st.session_state.chat_history:
            message(text, is_user=(role=="user"))
    else:
        # Fallback simple rendering
        for role, text in st.session_state.chat_history:
            if role == "user":
                st.markdown(f"**You:** {text}")
            else:
                st.markdown(f"**Bot:** {text}")

def value_from_field(field_key, user_text=None):
    """Map user input to numeric value per CFG fields.
       If it's a select, we already get value; for number, parse.
       For free text (not expected), we try to parse float/int.
    """
    field = CFG["fields"][field_key]
    typ = field.get("type", "number")
    if typ == "select":
        # user_text is label; map to value
        opts = {opt["label"]: opt["value"] for opt in field["options"]}
        return opts.get(user_text, None)
    elif typ == "number":
        # expect numeric
        try:
            # allow ints or floats
            v = float(user_text)
            step = field.get("step", 1.0)
            # cast to int if step is integer-like
            if float(step).is_integer():
                return int(round(v))
            return float(v)
        except Exception:
            return None
    else:
        # default: return raw
        return user_text

def ask_next_question():
    flow = CFG["flow"]
    idx = st.session_state.current_idx
    if idx >= len(flow):
        return None, None
    key = flow[idx]
    field = CFG["fields"][key]
    label = field["label"]
    return key, label

def numeric_or_label_widget(key):
    field = CFG["fields"][key]
    typ = field.get("type", "number")

    # Render appropriate widget; return (display_value, stored_value)
    if typ == "select":
        labels = [opt["label"] for opt in field["options"]]
        choice = st.selectbox(field["label"], labels, key=f"widget_{key}")
        # map to numeric
        mapping = {opt["label"]: opt["value"] for opt in field["options"]}
        val = mapping[choice]
        return choice, val
    elif typ == "number":
        minv = field.get("min", 0.0); maxv = field.get("max", 999.0); step = field.get("step", 1.0)
        # Use number_input; keep both display and stored the same
        if float(step).is_integer():
            v = st.number_input(field["label"], min_value=int(minv), max_value=int(maxv), step=int(step), key=f"widget_{key}")
            return str(v), int(v)
        else:
            v = st.number_input(field["label"], min_value=float(minv), max_value=float(maxv), step=float(step), key=f"widget_{key}")
            return str(v), float(v)
    else:
        # Unexpected: text_input fallback
        t = st.text_input(field["label"], key=f"widget_{key}")
        return t, t

def predict_and_band(row_dict):
    # Reorder to match training contract
    X = pd.DataFrame([[row_dict[f] for f in FEATURE_NAMES]], columns=FEATURE_NAMES)
    prob = float(model.predict_proba(X)[:, 1])
    low, med = THRESH["low"], THRESH["medium"]
    if prob < low:
        band = "Low"
    elif prob < med:
        band = "Medium"
    else:
        band = "High"
    return prob, band

def pie_chart(prob):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots()
    ax.pie([prob, 1-prob], labels=["Risk", "No Risk"], autopct='%1.1f%%', startangle=90)
    ax.axis('equal')
    return fig

def export_csv_log():
    if not st.session_state.log_rows:
        return None
    df = pd.DataFrame(st.session_state.log_rows)
    csv = df.to_csv(index=False).encode("utf-8")
    return csv

def export_pdf_summary(result):
    if not HAS_PDF:
        return None
    buffer = BytesIO()
    c = canvas.Canvas(buffer, pagesize=A4)
    width, height = A4
    y = height - 50
    c.setFont("Helvetica-Bold", 14)
    c.drawString(50, y, "Heart Disease Risk — Chatbot Summary")
    y -= 20
    c.setFont("Helvetica", 10)
    c.drawString(50, y, f"Timestamp: {datetime.utcnow().isoformat()}Z")
    y -= 30
    c.setFont("Helvetica-Bold", 12)
    c.drawString(50, y, "Inputs:")
    y -= 18
    c.setFont("Helvetica", 10)
    for k in CFG["flow"]:
        v = st.session_state.answers.get(k, "")
        c.drawString(60, y, f"{k}: {v}")
        y -= 14
        if y < 80:
            c.showPage(); y = height - 50; c.setFont("Helvetica", 10)
    y -= 10
    c.setFont("Helvetica-Bold", 12)
    c.drawString(50, y, "Result:")
    y -= 18
    c.setFont("Helvetica", 10)
    c.drawString(60, y, f"Probability: {result['prob']:.2%}")
    y -= 14
    c.drawString(60, y, f"Band: {result['band']}")
    y -= 14
    c.drawString(60, y, f"Decision threshold: {THRESH['decision']:.2f}")
    y -= 30
    c.setFont("Helvetica-Oblique", 9)
    c.drawString(50, y, CFG.get("disclaimer", "This tool is a research prototype and not medical advice."))
    c.save()
    buffer.seek(0)
    return buffer.getvalue()

# -----------------------------
# Main App
# -----------------------------
init_state()
st.title("Heart Disease Risk — Research Chatbot")
st.caption(CFG.get("disclaimer", "This tool is a research prototype and not medical advice."))

# Render chat so far
render_chat()

if not st.session_state.completed:
    # Ask next question
    key, label = ask_next_question()
    if key is None:
        st.session_state.completed = True
    else:
        # Render a widget for this question
        display_val, stored_val = numeric_or_label_widget(key)
        # Submit button for this step
        if st.button("Submit answer"):
            # Append to chat
            add_bot(label)
            add_user(display_val)
            # Save answer (store numeric code / number)
            st.session_state.answers[key] = stored_val
            st.session_state.current_idx += 1
            st.rerun()
else:
    # All answers collected -> predict
    add_bot("Thanks. Let me calculate your risk based on your answers.")
    render_chat()

    # Build row dict including all features
    row = {k: st.session_state.answers.get(k) for k in CFG["flow"]}
    missing = [k for k, v in row.items() if v is None]
    if missing:
        st.warning(f"Some inputs are missing: {missing}. Please restart the chat.")
    else:
        prob, band = predict_and_band(row)
        st.subheader(f"Predicted risk: {prob:.2%} — {band}")
        st.caption(f"Decision threshold for classification: {THRESH['decision']:.2f}")

        # Pie chart
        fig = pie_chart(prob)
        st.pyplot(fig)

        # Log row for CSV
        log_row = {"timestamp": datetime.utcnow().isoformat()+"Z", **row, "probability": prob, "band": band}
        st.session_state.log_rows.append(log_row)

        # Downloads
        col1, col2 = st.columns(2)
        with col1:
            csv = export_csv_log()
            if csv:
                st.download_button("Download CSV log", data=csv, file_name="heart_risk_log.csv", mime="text/csv")
        with col2:
            pdf_bytes = export_pdf_summary({"prob": prob, "band": band})
            if pdf_bytes:
                st.download_button("Download PDF summary", data=pdf_bytes, file_name="heart_risk_summary.pdf", mime="application/pdf")

        # Restart option
        if st.button("Start over"):
            for k in ["chat_history", "answers", "current_idx", "completed"]:
                if k in st.session_state: del st.session_state[k]
            st.rerun()
