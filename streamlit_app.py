
import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
import json

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="TomatoGuard-AI",
    page_icon="🌿",
    layout="centered"
)

# ---------------- BACKGROUND & DESIGN ----------------
st.markdown("""
<style>
.stApp {
    background:
        linear-gradient(
            rgba(255, 255, 255, 0.86),
            rgba(245, 250, 245, 0.91)
        ),
        url("https://images.unsplash.com/photo-1470252649378-9c29740c9fa8?w=1920");
    background-size: cover;
    background-position: center;
    background-attachment: fixed;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
    max-width: 900px;
}

h1 {
    color: #245c38 !important;
    text-align: center;
    font-weight: 700;
}

h2, h3 {
    color: #2e6842 !important;
}

p, label, .stMarkdown {
    color: #304b38;
}

div[data-testid="stFileUploader"] {
    background: rgba(255, 255, 255, 0.85);
    padding: 18px;
    border-radius: 14px;
    border: 1px solid #d5e6d7;
}

div[data-testid="stButton"] button {
    background-color: #388e3c;
    color: white;
    border: none;
    border-radius: 9px;
    padding: 0.55rem 1.5rem;
    font-weight: 600;
}

div[data-testid="stButton"] button:hover {
    background-color: #286b30;
    color: white;
}

div[data-testid="stMetric"] {
    background: rgba(255, 255, 255, 0.85);
    padding: 15px;
    border-radius: 12px;
}

footer {
    visibility: hidden;
}
</style>
""", unsafe_allow_html=True)


# ---------------- LOAD MODEL ----------------
@st.cache_resource
def load_model():
    return tf.keras.models.load_model("tomato_disease_model_v2.keras")

@st.cache_data
def load_class_names():
    with open("class_names_v2.json", "r") as file:
        return json.load(file)

try:
    model = load_model()
    class_names = load_class_names()
except Exception as e:
    st.error(f"Unable to load the model or class names: {e}")
    st.stop()


# ---------------- HOMEPAGE ----------------
st.title("🌿 TomatoGuard-AI")

st.markdown(
    "<h3 style='text-align:center;'>"
    "AI-Based Crop Disease Detection and Prediction System"
    "</h3>",
    unsafe_allow_html=True
)

st.markdown(
    "<p style='text-align:center; font-size:16px;'>"
    "Helping identify possible tomato leaf diseases through Deep Learning."
    "</p>",
    unsafe_allow_html=True
)

st.divider()


# ---------------- IMAGE UPLOAD ----------------
st.subheader("🍃 Upload Your Leaf Image")

st.write(
    "Upload a clear image of a tomato leaf to identify "
    "possible diseases using our AI model."
)

uploaded_file = st.file_uploader(
    "Choose a tomato leaf image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")

    st.image(
        image,
        caption="Uploaded Leaf Image",
        use_container_width=True
    )

    if st.button("🔍 Predict Disease", use_container_width=True):

        with st.spinner("Analyzing the leaf image..."):

            resized_image = image.resize((128, 128))
            image_array = np.array(resized_image)
            image_array = np.expand_dims(image_array, axis=0)

            predictions = model.predict(image_array, verbose=0)[0]

            predicted_index = int(np.argmax(predictions))
            predicted_class = class_names[predicted_index]
            confidence = float(predictions[predicted_index]) * 100

            top_indices = np.argsort(predictions)[-3:][::-1]

        st.divider()
        st.subheader("🌱 Prediction Result")

        st.success(f"Predicted Disease: {predicted_class}")

        st.metric(
            label="Confidence Score",
            value=f"{confidence:.2f}%"
        )

        st.subheader("Top 3 Predictions")

        for index in top_indices:
            name = class_names[int(index)]
            score = float(predictions[index]) * 100

            st.write(f"**{name.replace('_', ' ')} — {score:.2f}%**")
            st.progress(float(score / 100))

        st.info(
            "This is an AI-based prediction, not a definitive "
            "agricultural diagnosis."
        )

else:
    st.info("Please upload a tomato leaf image to get started.")


# ---------------- FOOTER ----------------
st.divider()

st.markdown(
    "<p style='text-align:center; color:#55745d;'>"
    "🌿 TomatoGuard-AI | AI-Based Crop Disease Detection"
    "</p>",
    unsafe_allow_html=True
)
