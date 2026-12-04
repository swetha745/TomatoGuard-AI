
import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
import json

# ---------------- PAGE CONFIGURATION ----------------

st.set_page_config(
    page_title="TomatoGuard-AI",
    page_icon="🌿",
    layout="centered"
)

# ---------------- CUSTOM DESIGN ----------------

st.markdown("""
<style>
.stApp {
    background: linear-gradient(180deg, #f4faf4 0%, #ffffff 100%);
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 850px;
}

.main-title {
    color: #28643b;
    font-size: 42px;
    font-weight: 800;
    text-align: center;
    margin-bottom: 5px;
}

.subtitle {
    color: #52765c;
    text-align: center;
    font-size: 17px;
    margin-bottom: 10px;
}

.description {
    color: #637968;
    text-align: center;
    font-size: 14px;
    margin-bottom: 30px;
}

.section-title {
    color: #28643b;
    font-size: 22px;
    font-weight: 700;
}

.upload-box {
    background-color: #f0f8f0;
    border: 1px solid #c9dfcc;
    border-radius: 15px;
    padding: 20px;
    margin-top: 15px;
}

.result-box {
    background-color: #eff8ef;
    border: 1px solid #c9dfcc;
    border-radius: 15px;
    padding: 20px;
    margin-top: 20px;
}

.footer {
    text-align: center;
    color: #78917d;
    font-size: 12px;
    margin-top: 35px;
}

.stButton > button {
    background-color: #388e4c;
    color: white;
    border-radius: 10px;
    border: none;
    width: 100%;
    font-weight: 600;
    padding: 10px;
}

.stButton > button:hover {
    background-color: #28643b;
    color: white;
}
</style>
""", unsafe_allow_html=True)

# ---------------- MODEL AND CLASS NAMES ----------------

MODEL_PATH = "tomato_disease_model_v2.keras"
CLASS_PATH = "class_names_v2.json"

@st.cache_resource
def load_model():
    return tf.keras.models.load_model(MODEL_PATH)

@st.cache_data
def load_classes():
    with open(CLASS_PATH, "r") as f:
        return json.load(f)

# ---------------- HEADER ----------------

st.markdown(
    '<div class="main-title">🌿 TomatoGuard-AI</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">AI-Based Crop Disease Detection and Prediction System</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="description">Helping identify possible tomato leaf diseases through Deep Learning.</div>',
    unsafe_allow_html=True
)

st.divider()

# ---------------- IMAGE UPLOAD ----------------

st.markdown(
    '<div class="section-title">🌱 Upload Your Leaf Image</div>',
    unsafe_allow_html=True
)

st.write(
    "Choose a clear tomato leaf image to analyze and predict its possible disease."
)

uploaded_file = st.file_uploader(
    "Select a tomato leaf image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    st.image(
        image,
        caption="Uploaded Tomato Leaf",
        use_container_width=True
    )

    if st.button("🌿 Predict Disease"):

        with st.spinner("Analyzing the leaf image..."):

            model = load_model()
            class_names = load_classes()

            resized = image.resize((128, 128))
            img_array = np.array(resized, dtype=np.float32)
            img_array = np.expand_dims(img_array, axis=0)

            predictions = model.predict(
                img_array,
                verbose=0
            )[0]

            top_index = int(np.argmax(predictions))

            disease = class_names[top_index]
            confidence = float(predictions[top_index]) * 100

        # ---------------- PREDICTION RESULT ----------------

        st.success("Prediction completed successfully!")

        st.markdown(
            '<div class="section-title">🔍 Prediction Result</div>',
            unsafe_allow_html=True
        )

        st.markdown(
            f"""
            <div class="result-box">
                <h3 style="color:#28643b;">Predicted Disease</h3>
                <h2 style="color:#263829;">{disease.replace("_", " ")}</h2>
            </div>
            """,
            unsafe_allow_html=True
        )

        st.metric(
            label="Prediction Confidence",
            value=f"{confidence:.2f}%"
        )

        # ---------------- TOP 3 PREDICTIONS ----------------

        st.markdown(
            '<div class="section-title">📊 Top 3 Predictions</div>',
            unsafe_allow_html=True
        )

        top_three = np.argsort(predictions)[-3:][::-1]

        for index in top_three:
            percentage = float(predictions[index]) * 100

            st.write(
                f"**{class_names[index].replace('_', ' ')}** — {percentage:.2f}%"
            )

            st.progress(min(max(percentage / 100, 0.0), 1.0))

        st.info(
            "This is an AI-based prediction, not a definitive agricultural diagnosis."
        )

# ---------------- FOOTER ----------------

st.markdown(
    """
    <div class="footer">
        🌿 TomatoGuard-AI | AI-Based Crop Disease Detection<br>
        Powered by Deep Learning and CNN
    </div>
    """,
    unsafe_allow_html=True
)
