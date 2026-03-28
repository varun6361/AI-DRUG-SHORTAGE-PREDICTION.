import streamlit as st
import pandas as pd
import numpy as np
import pickle
from tensorflow.keras.models import load_model
from sklearn.preprocessing import MinMaxScaler

st.title("💊 AI Drug Shortage Prediction System")

# Load data
df = pd.read_csv("salesdaily.csv")

drug_cols = ['M01AB','M01AE','N02BA','N02BE','N05B','N05C','R03','R06']

# Load models
models = pickle.load(open("drug_models.pkl", "rb"))
lstm = load_model("lstm_model.h5", compile=False)

st.subheader("📊 Latest Drug Demand")
latest = df.iloc[-1][drug_cols]
st.bar_chart(latest)

# -------------------------------
# 🔮 SMART PREDICTION
# -------------------------------
st.subheader("🧠 Smart Drug Shortage Prediction")

drug = st.selectbox("Select Drug", drug_cols)

if st.button("Predict Smart Risk"):

    # -------------------
    # XGBOOST INPUT (AUTO)
    # -------------------
    lag1 = df[drug].iloc[-1]
    lag7 = df[drug].iloc[-7]

    month = pd.to_datetime(df.iloc[-1]['datum']).month
    weekday = pd.to_datetime(df.iloc[-1]['datum']).weekday()

    input_data = np.array([[lag1, lag7, month, weekday]])

    model = models[drug]

    xgb_prob = model.predict_proba(input_data)[0][1]

    # -------------------
    # LSTM INPUT
    # -------------------
    data = df[drug].values[-30:].reshape(-1,1)

    scaler = MinMaxScaler()
    data_scaled = scaler.fit_transform(data)

    lstm_pred = float(lstm.predict(data_scaled.reshape(1,30,1))[0][0])

    # Normalize LSTM output
    lstm_score = lstm_pred / max(data)

    # -------------------
    # FINAL RISK SCORE
    # -------------------
    final_risk = float((0.7 * xgb_prob + 0.3 * lstm_score))

    # -------------------
    # OUTPUT
    # -------------------
    st.write(f"📊 XGBoost Risk: {xgb_prob:.2f}")
    st.write(f"📈 Future Demand Score: {float(lstm_score):.2f}")
    st.write(f"🚨 Final Risk Score: {final_risk:.2f}")

    if final_risk > 0.5:
        st.error(f"⚠️ HIGH SHORTAGE RISK for {drug}")
    else:
        st.success(f"✅ LOW RISK for {drug}")


st.subheader("📈 7-Day Demand Forecast")

if st.button("Show 7-Day Forecast"):

    data = df[drug].values[-30:].reshape(-1,1)

    scaler = MinMaxScaler()
    data_scaled = scaler.fit_transform(data)

    future = []
    temp = data_scaled.flatten().tolist()

    for i in range(7):
        input_seq = np.array(temp[-30:]).reshape(1,30,1)
        pred = lstm.predict(input_seq)[0][0]

        future.append(pred)
        temp.append(pred)

    # Convert back to original scale
    future = scaler.inverse_transform(np.array(future).reshape(-1,1))

    st.line_chart(future)

st.subheader("📊 Multi-Drug Risk Comparison")

if st.button("Compare All Drugs"):

    risks = {}

    for drug_name in drug_cols:

        lag1 = df[drug_name].iloc[-1]
        lag7 = df[drug_name].iloc[-7]

        month = pd.to_datetime(df.iloc[-1]['datum']).month
        weekday = pd.to_datetime(df.iloc[-1]['datum']).weekday()

        input_data = np.array([[lag1, lag7, month, weekday]])

        model = models[drug_name]
        xgb_prob = float(model.predict_proba(input_data)[0][1])

        # LSTM
        data = df[drug_name].values[-30:].reshape(-1,1)

        scaler = MinMaxScaler()
        data_scaled = scaler.fit_transform(data)

        lstm_pred = float(lstm.predict(data_scaled.reshape(1,30,1))[0][0])
        lstm_score = float(lstm_pred / max(data))

        final_risk = float(0.7 * xgb_prob + 0.3 * lstm_score)

        risks[drug_name] = final_risk

    risk_df = pd.DataFrame(list(risks.items()), columns=['Drug', 'Risk'])

    st.bar_chart(risk_df.set_index('Drug'))

st.subheader("🧠 News-Based Risk (Light AI)")

news = st.text_area("Enter News about Drug")

if st.button("Analyze News"):

    negative_words = ["shortage", "delay", "crisis", "lack", "deficit"]

    risk_score = 0

    for word in negative_words:
        if word in news.lower():
            risk_score += 1

    if risk_score > 0:
        st.error("⚠️ Potential Drug Shortage from News")
    else:
        st.success("✅ No Risk from News")

import requests

API_URL = "https://api-inference.huggingface.co/models/dmis-lab/biobert-base-cased-v1.1"
headers = {"Authorization": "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"}

def query(payload):
    response = requests.post(API_URL, headers=headers, json=payload)
    return response.json()


st.subheader("🧠 BioBERT News Risk (API)")

news = st.text_area("Enter Medical News")

if st.button("Analyze with BioBERT"):

    result = query({"inputs": news})

    try:
        score = result[0][0]['score']
        label = result[0][0]['label']

        st.write(f"Prediction: {label}")
        st.write(f"Confidence: {score:.2f}")

        if score > 0.6:
            st.error("⚠️ Potential Drug Shortage Risk (BioBERT)")
        else:
            st.success("✅ Low Risk (BioBERT)")

    except:
        st.warning("⚠️ Model loading... try again in few seconds")



# -------------------
# FINAL AI RISK SYSTEM
# -------------------

if st.button("Predict Smart Risk", key="predict_main"):

    # -------------------
    # XGBOOST
    # -------------------
    lag1 = df[drug].iloc[-1]
    lag7 = df[drug].iloc[-7]

    month = pd.to_datetime(df.iloc[-1]['datum']).month
    weekday = pd.to_datetime(df.iloc[-1]['datum']).weekday()

    input_data = np.array([[lag1, lag7, month, weekday]])

    model = models[drug]
    xgb_prob = float(model.predict_proba(input_data)[0][1])

    # -------------------
    # LSTM
    # -------------------
    data = df[drug].values[-30:].reshape(-1,1)

    scaler = MinMaxScaler()
    data_scaled = scaler.fit_transform(data)

    lstm_pred = float(lstm.predict(data_scaled.reshape(1,30,1))[0][0])
    lstm_score = float(lstm_pred / max(data))

    # -------------------
    # BIOBERT (NEWS)
    # -------------------
    bio_score = 0.0

    if news.strip() != "":
        result = query({"inputs": news})

        try:
            bio_score = float(result[0][0]['score'])
        except:
            bio_score = 0.2   # fallback if API fails

    # -------------------
    # FINAL RISK
    # -------------------
    final_risk = float(
        0.7 * xgb_prob +
        0.2 * lstm_score +
        0.1 * bio_score
    )

    # -------------------
    # OUTPUT
    # -------------------
    st.write(f"📊 XGBoost Risk: {xgb_prob:.2f}")
    st.write(f"📈 LSTM Future Score: {lstm_score:.2f}")
    st.write(f"🧠 BioBERT Score: {bio_score:.2f}")
    st.write(f"🚨 Final Risk Score: {final_risk:.2f}")

    # -------------------
    # DECISION
    # -------------------
    if final_risk > 0.6:
        st.error(f"🚨 HIGH SHORTAGE RISK for {drug}")
    elif final_risk > 0.4:
        st.warning(f"⚠️ MODERATE RISK for {drug}")
    else:
        st.success(f"✅ LOW RISK for {drug}")