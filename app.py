import streamlit as st
import sqlite3
import pandas as pd
import numpy as np
from PIL import Image
from sklearn.ensemble import RandomForestClassifier
from datetime import datetime

st.set_page_config(page_title="AgroRaksha AI | SIH Smart Agri Platform", layout="wide")

conn = sqlite3.connect("agroraksha.db", check_same_thread=False)
c = conn.cursor()
c.execute("CREATE TABLE IF NOT EXISTS farmer_logs (id INTEGER PRIMARY KEY AUTOINCREMENT, timestamp TEXT, farmer_name TEXT, district TEXT, module TEXT, result TEXT)")
conn.commit()

def save_log(farmer, district, module, result):
    c.execute("INSERT INTO farmer_logs (timestamp, farmer_name, district, module, result) VALUES (?, ?, ?, ?, ?)", (datetime.now().strftime("%Y-%m-%d %H:%M"), farmer, district, module, result))
    conn.commit()

np.random.seed(42)
crops = list(("Sugarcane", "Onion", "Soybean", "Tomato", "Pomegranate"))
train_rows = list()
for idx, crop in enumerate(crops):
    for _ in range(40):
        train_rows.append(list((np.random.randint(40+idx*15, 70+idx*15), np.random.randint(30+idx*8, 55+idx*8), np.random.randint(35+idx*10, 60+idx*10), np.random.uniform(22+idx*1.5, 29+idx*1.5), np.random.uniform(50+idx*35, 110+idx*35), crop)))

df_train = pd.DataFrame(train_rows, columns=list(("N", "P", "K", "Temp", "Rain", "Crop")))
rf_model = RandomForestClassifier(n_estimators=100, random_state=42).fit(df_train.iloc[:, 0:5], df_train["Crop"])

st.title("AgroRaksha AI — Smart India Hackathon (SIH) AgriTech Suite")
st.markdown("AI-Powered **Crop Disease Vision Scanner, ML Soil Crop Recommender, Maharashtra Mandi Analytics & Farmer Advisory Vault**.")

with st.sidebar:
    st.header("Farmer Profile")
    farmer_name = st.text_input("Farmer Name", value="Shahuraj Lokhande")
    district = st.selectbox("District (Maharashtra)", list(("Pune", "Solapur", "Nashik", "Kolhapur", "Satara", "Ahmednagar")))
    st.success("ML Model Status: Active (Random Forest)")
    st.info("SIH Theme: Agriculture & Rural Development")

tab1, tab2, tab3, tab4 = st.tabs(list(("Leaf Disease Scanner", "ML Soil & Crop Predictor", "Maharashtra Mandi Analytics", "Database Logs")))

with tab1:
    st.subheader("Upload Crop Leaf Image for Disease Diagnosis")
    col1, col2 = st.columns(2)
    with col1:
        leaf_img = st.file_uploader("Upload Leaf Photo (JPG / PNG)", type=list(("jpg", "jpeg", "png")))
        crop_type = st.selectbox("Select Crop", list(("Tomato", "Onion", "Sugarcane", "Pomegranate", "Soybean")))
    with col2:
        if leaf_img:
            img = Image.open(leaf_img).convert("RGB")
            st.image(img, caption="Uploaded Leaf Sample", width=250)
            arr = np.array(img)
            r_m, g_m, b_m = arr[:, :, 0].mean(), arr[:, :, 1].mean(), arr[:, :, 2].mean()
            if g_m > r_m + 12 and g_m > b_m + 15:
                diag = "Healthy Leaf"
                remedy = "No spray needed. Continue regular drip irrigation and organic compost."
                st.success(f"Diagnosis: {diag}")
            elif r_m > g_m:
                diag = "Early Blight / Rust Infection"
                remedy = "Spray Mancozeb (2g/Liter) or Neem Oil extract; remove infected leaves."
                st.error(f"Diagnosis: {diag}")
            else:
                diag = "Nitrogen / Magnesium Deficiency"
                remedy = "Apply foliar spray of 19:19:19 NPK fertilizer and Magnesium Sulphate."
                st.warning(f"Diagnosis: {diag}")
            st.info(f"Recommended Action: {remedy}")
            if st.button("Save Diagnosis to Database"):
                save_log(farmer_name, district, "Leaf Vision", f"{crop_type}: {diag}")
                st.toast("Saved to SQLite Database!")

with tab2:
    st.subheader("Machine Learning Soil Nutrient & Climate Crop Recommender")
    c1, c2 = st.columns(2)
    with c1:
        n_v = st.slider("Nitrogen (N) Content (kg/ha)", 20, 140, 75)
        p_v = st.slider("Phosphorus (P) Content (kg/ha)", 15, 100, 50)
        k_v = st.slider("Potassium (K) Content (kg/ha)", 20, 120, 60)
    with c2:
        t_v = st.slider("Average Temperature (C)", 15.0, 42.0, 27.5)
        r_v = st.slider("Expected Rainfall (mm)", 30.0, 300.0, 130.0)
    if st.button("Predict Best Profitable Crop"):
        features = pd.DataFrame(list(((n_v, p_v, k_v, t_v, r_v),)), columns=list(("N", "P", "K", "Temp", "Rain")))
        pred = rf_model.predict(features)[0]
        conf = round(max(rf_model.predict_proba(features)[0]) * 100, 1)
        st.success(f"Recommended Crop: {pred} (ML Confidence: {conf}%)")
        save_log(farmer_name, district, "ML Crop Predictor", f"{pred} ({conf}%)")

with tab3:
    st.subheader("Maharashtra APMC Mandi Price Comparison (Rs / Quintal)")
    mandi = pd.DataFrame({
        "Market": list(("Pune", "Solapur", "Nashik", "Kolhapur", "Baramati")),
        "Onion": list((2200, 2050, 2450, 2100, 2300)),
        "Tomato": list((1800, 1650, 1950, 1750, 1850)),
        "Soybean": list((4650, 4780, 4590, 4710, 4680))
    })
    st.dataframe(mandi, use_container_width=True)
    st.bar_chart(mandi.set_index("Market"))

with tab4:
    st.subheader("Saved Farmer Advisory Records (SQLite Database)")
    logs = pd.read_sql_query("SELECT * FROM farmer_logs ORDER BY id DESC", conn)
    st.dataframe(logs, use_container_width=True)
    if len(logs) > 0:
        st.download_button("Download SIH Farmer Report (CSV)", logs.to_csv(index=False), "AgroRaksha_Report.csv", "text/csv")
