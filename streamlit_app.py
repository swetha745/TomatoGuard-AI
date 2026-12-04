import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
import json
import html

# ==================================================
# PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="TomatoGuard-AI",
    page_icon="🌿",
    layout="centered"
)

MODEL_PATH = "tomato_disease_model_v2.keras"
CLASS_PATH = "class_names_v2.json"


# ==================================================
# CUSTOM CSS DESIGN
# ==================================================

st.markdown("""
<style>

.stApp {
    background: linear-gradient(
        180deg,
        #eaf5e9 0%,
        #f7fbf7 45%,
        #ffffff 100%
    );
}

.block-container {
    max-width: 900px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

/* Botanical hero banner */

.hero {
    background: linear-gradient(120deg, #e2f1e2, #f5faf3);
    border: 1px solid #d5e8d5;
    border-radius: 22px;
    padding: 30px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 15px;
    margin-bottom: 30px;
}

.hero-title {
    color: #245b36;
    font-size: 36px;
    font-weight: 800;
    margin: 0;
}

.hero-subtitle {
    color: #466b50;
    font-size: 17px;
    margin-top: 12px;
    line-height: 1.5;
}

.hero-description {
    color: #68816c;
    font-size: 14px;
    margin-top: 10px;
}

.hero-art {
    width: 145px;
    min-width: 100px;
    height: auto;
}

/* Section headings */

.section-heading {
    color: #28643b;
    font-size: 23px;
    font-weight: 750;
    margin-bottom: 8px;
}

.section-description {
    color: #667c69;
    font-size: 14px;
    margin-bottom: 15px;
}

/* Upload card */

[data-testid="stVerticalBlockBorderWrapper"] {
    background: rgba(255,255,255,0.96);
    border: 1px solid #d8e8d9;
    border-radius: 18px;
    padding: 15px;
    box-shadow: 0 5px 20px rgba(44, 94, 53, 0.06);
}

/* File uploader */

[data-testid="stFileUploader"] section {
    background: #f4faf4;
    border: 1px dashed #9bbf9f;
    border-radius: 13px;
}

/* Predict button */

.stButton > button {
    background-color: #39834b;
    color: white;
    border: none;
    border-radius: 11px;
    min-height: 45px;
    font-weight: 700;
    width: 100%;
}

.stButton > button:hover {
    background-color: #28643b;
    color: white;
    border: none;
}

/* Prediction result */

.prediction-card {
    background: linear-gradient(120deg, #edf7ed, #ffffff);
    border: 1px solid #cce2ce;
    border-radius: 17px;
    padding: 22px;
    margin-top: 12px;
}

.prediction-label {
    color: #63806a;
    font-size: 14px;
    font-weight: 600;
}

.prediction-name {
    color: #245b36;
    font-size: 25px;
    font-weight: 800;
    margin-top: 8px;
}

/* Footer */

.footer {
    text-align: center;
    color: #829785;
    font-size: 12px;
    margin-top: 35px;
    line-height: 1.8;
}

</style>
""", unsafe_allow_html=True)


# ==================================================
# LOAD CNN MODEL AND CLASS NAMES
# ==================================================

@st.cache_resource
def load_model():
    return tf.keras.models.load_model(MODEL_PATH)


@st.cache_data
def load_classes():
    with open(CLASS_PATH, "r") as f:
        return json.load(f)


# ==================================================
# BOTANICAL HERO BANNER
# ==================================================

st.markdown("""
<div class="hero">

    <div>
        <div class="hero-title">🌿 TomatoGuard-AI</div>

        <div class="hero-subtitle">
            AI-Based Crop Disease Detection
            and Prediction System
        </div>

        <div class="hero-description">
            Helping identify possible tomato leaf
            diseases through Deep Learning.
        </div>
    </div>

    <svg class="hero-art"
         viewBox="0 0 180 180"
         xmlns="http://www.w3.org/2000/svg">

        <path d="M88 158 C85 115 91 72 119 25"
              fill="none"
              stroke="#477d4d"
              stroke-width="5"
              stroke-linecap="round"/>

        <path d="M105 95 C55 92 37 55 42 25
                 C83 29 110 52 105 95Z"
              fill="#76ae75"/>

        <path d="M105 95 C55 92 37 55 42 25"
              fill="none"
              stroke="#477d4d"
              stroke-width="2"/>

        <path d="M112 70 C112 30 145 8 166 13
                 C167 50 145 75 112 70Z"
              fill="#a0c99a"/>

        <path d="M112 70 C112 30 145 8 166 13"
              fill="none"
              stroke="#477d4d"
              stroke-width="2"/>

        <path d="M91 130 C54 143 31 124 24 100
                 C56 89 84 102 91 130Z"
              fill="#8dbb83"/>

        <path d="M91 130 C54 143 31 124 24 100"
              fill="none"
              stroke="#477d4d"
              stroke-width="2"/>

        <circle cx="119" cy="25" r="5"
                fill="#477d4d"/>

    </svg>

</div>
""", unsafe_allow_html=True)


# ==================================================
# IMAGE UPLOAD SECTION
# ==================================================

with st.container(border=True):

    st.markdown(
        '<div class="section-heading">'
        '🌱 Upload Your Leaf Image'
        '</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="section-description">'
        'Choose a clear tomato leaf image to identify '
        'its possible disease.'
        '</div>',
        unsafe_allow_html=True
    )

    uploaded_file = st.file_uploader(
        "Choose a tomato leaf image",
        type=["jpg", "jpeg", "png"]
    )

    if uploaded_file is not None:

        image = Image.open(uploaded_file).convert("RGB")

        st.image(
            image,
            caption="Your Uploaded Tomato Leaf",
            use_container_width=True
        )

        predict_button = st.button(
            "🌿 Predict Disease",
            use_container_width=True
        )

        if predict_button:

            with st.spinner("Analyzing your leaf image..."):

                model = load_model()
                class_names = load_classes()

                resized = image.resize((128, 128))

                img_array = np.array(
                    resized,
                    dtype=np.float32
                )

                img_array = np.expand_dims(
                    img_array,
                    axis=0
                )

                predictions = model.predict(
                    img_array,
                    verbose=0
                )[0]

                top_index = int(np.argmax(predictions))

                disease = class_names[top_index]

                confidence = (
                    float(predictions[top_index]) * 100
                )

            # ======================================
            # PREDICTION RESULT
            # ======================================

            st.success("Prediction completed successfully!")

            safe_disease = html.escape(
                str(disease).replace("_", " ")
            )

            st.markdown(
                '<div class="section-heading">'
                '🔍 Prediction Result'
                '</div>',
                unsafe_allow_html=True
            )

            st.markdown(
                f"""
                <div class="prediction-card">

                    <div class="prediction-label">
                        PREDICTED DISEASE
                    </div>

                    <div class="prediction-name">
                        {safe_disease}
                    </div>

                </div>
                """,
                unsafe_allow_html=True
            )

            st.metric(
                label="Prediction Confidence",
                value=f"{confidence:.2f}%"
            )

            # ======================================
            # TOP THREE PREDICTIONS
            # ======================================

            st.markdown(
                '<div class="section-heading">'
                '📊 Top 3 Predictions'
                '</div>',
                unsafe_allow_html=True
            )

            top_three = np.argsort(
                predictions
            )[-3:][::-1]

            for index in top_three:

                percentage = (
                    float(predictions[index]) * 100
                )

                safe_name = html.escape(
                    str(class_names[index]).replace("_", " ")
                )

                st.write(
                    f"**{safe_name}** — {percentage:.2f}%"
                )

                st.progress(
                    min(max(percentage / 100, 0.0), 1.0)
                )

            st.info(
                "This is an AI-based prediction, not a "
                "definitive agricultural diagnosis."
            )

    else:

        st.caption(
            "Upload a tomato leaf image to get started."
        )


# ==================================================
# FOOTER
# ==================================================

st.markdown("""
<div class="footer">

    🌿 TomatoGuard-AI<br>

    AI-Based Crop Disease Detection and Prediction System<br>

    Powered by Deep Learning and CNN

</div>
""", unsafe_allow_html=True)
