import streamlit as st
import pandas as pd
import pickle

# Load model
model = pickle.load(open("model.pkl", "rb"))
df = pd.read_csv("final_dataset.csv")

symptoms = list(df.columns[:-1])

# Page config
st.set_page_config(page_title="Data Dynamos - AI Disease Predictor", page_icon="🧠", layout="wide")

# Custom CSS
st.markdown("""
<style>
.main {
    background-color: #f4f6f9;
}
.title {
    text-align: center;
    font-size: 42px;
    font-weight: bold;
    color: #1f4e79;
}
.subtitle {
    text-align: center;
    font-size: 18px;
    color: #555;
    margin-bottom: 20px;
}
.group {
    text-align: center;
    font-size: 20px;
    font-weight: bold;
    color: #e67e22;
    margin-bottom: 30px;
}
.card {
    padding: 20px;
    border-radius: 15px;
    background-color: white;
    box-shadow: 0px 4px 12px rgba(0,0,0,0.1);
}
.footer {
    text-align: center;
    color: gray;
    font-size: 14px;
}
</style>
""", unsafe_allow_html=True)

# Header
st.markdown('<div class="title">🩺 AI Disease Prediction System</div>', unsafe_allow_html=True)
st.markdown('<div class="group">🚀 Developed by Data Dynamos</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">Select your symptoms and get instant AI prediction</div>', unsafe_allow_html=True)

# Layout
col1, col2 = st.columns([2,1])

# LEFT PANEL
with col1:
    st.markdown('<div class="card">', unsafe_allow_html=True)

    selected = st.multiselect("🔍 Select Symptoms:", symptoms)

    if st.button("🚀 Predict Disease"):
        if len(selected) == 0:
            st.warning("⚠️ Please select at least one symptom")
        else:
            input_data = [1 if s in selected else 0 for s in symptoms]

            result = model.predict([input_data])[0]

            st.success(f"🧾 Predicted Disease: **{result}**")

            # Top 3 predictions
            try:
                probs = model.predict_proba([input_data])[0]
                top3 = sorted(zip(model.classes_, probs), key=lambda x: x[1], reverse=True)[:3]

                st.markdown("### 🔝 Top Predictions")
                for d, p in top3:
                    st.write(f"👉 {d} ({round(p*100,2)}%)")
            except:
                pass

            st.info("💡 This is for educational purposes only")

    st.markdown('</div>', unsafe_allow_html=True)

# RIGHT PANEL
with col2:
    st.markdown('<div class="card">', unsafe_allow_html=True)

    st.subheader("📊 About Project")
    st.write("""
    **Data Dynamos** present an AI-powered disease prediction system.

    ✔ Uses Machine Learning (Random Forest)  
    ✔ Trained on Kaggle dataset  
    ✔ Supports hundreds of symptoms  
    ✔ Fast and user-friendly interface  
    """)

    st.markdown('</div>', unsafe_allow_html=True)

# Footer
st.markdown("---")
st.markdown('<div class="footer">Made with ❤️ by Data Dynamos</div>', unsafe_allow_html=True)