
import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
import json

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
# LIGHT GREEN THEME
# ==================================================

st.markdown("""
<style>

.stApp {
    background: linear-gradient(
        180deg,
        #eaf5e9,
        #f7fbf7,
        #ffffff
    );
}

.block-container {
    max-width: 850px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

h1 {
    color: #28643b !important;
    font-weight: 800 !important;
}

h2, h3 {
    color: #28643b !important;
}

.stButton > button {
    background-color: #39834b;
    color: white;
    border: none;
    border-radius: 10px;
    min-height: 45px;
    font-weight: 700;
    width: 100%;
}

.stButton > button:hover {
    background-color: #28643b;
    color: white;
}

[data-testid="stFileUploader"] section {
    background-color: #f4faf4;
    border: 1px dashed #9bbf9f;
    border-radius: 12px;
}

[data-testid="stMetric"] {
    background-color: #f0f8f0;
    border: 1px solid #d3e7d4;
    padding: 15px;
    border-radius: 12px;
}

</style>
""", unsafe_allow_html=True)


# ==================================================
# LOAD MODEL AND CLASS NAMES
# ==================================================

@st.cache_resource
def load_model():
    return tf.keras.models.load_model(MODEL_PATH)


@st.cache_data
def load_classes():
    with open(CLASS_PATH, "r") as file:
        return json.load(file)


# ==================================================
# HEADER
# ==================================================

st.title("🌿 TomatoGuard-AI")

st.subheader(
    "AI-Based Crop Disease Detection and Prediction System"
)

st.write(
    "Helping identify possible tomato leaf diseases "
    "through Deep Learning."
)

st.divider()


# ==================================================
# BOTANICAL IMAGE BANNER
# ==================================================

st.image(
    "https://images.unsplash.com/photo-1518531933037-91b2f5f229cc?w=1200",
    caption="Nature-inspired plant health detection",
    use_container_width=True
)


# ==================================================
# IMAGE UPLOAD SECTION
# ==================================================

with st.container(border=True):

    st.header("🌱 Upload Your Leaf Image")

    st.write(
        "Choose a clear tomato leaf image to identify "
        "its possible disease."
    )

    uploaded_file = st.file_uploader(
        "Choose a tomato leaf image",
        type=["jpg", "jpeg", "png"]
    )

    if uploaded_file is not None:

        image = Image.open(uploaded_file).convert("RGB")

        st.image(
            image,
            caption="Uploaded Tomato Leaf",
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

            st.header("🔍 Prediction Result")

            st.subheader(
                disease.replace("_", " ")
            )

            st.metric(
                "Prediction Confidence",
                f"{confidence:.2f}%"
            )

            st.divider()

            # ======================================
            # TOP THREE PREDICTIONS
            # ======================================

            st.header("📊 Top 3 Predictions")

            top_three = np.argsort(
                predictions
            )[-3:][::-1]

            for index in top_three:

                percentage = (
                    float(predictions[index]) * 100
                )

                st.write(
                    f"**{class_names[index].replace('_', ' ')}**"
                )

                st.progress(
                    min(max(percentage / 100, 0.0), 1.0)
                )

                st.caption(
                    f"Confidence: {percentage:.2f}%"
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

st.divider()

st.caption(
    "🌿 TomatoGuard-AI | AI-Based Crop Disease Detection "
    "and Prediction System"
)

st.caption(
    "Powered by Deep Learning and CNN"
)
