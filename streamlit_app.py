import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
import json
import os

st.set_page_config(
    page_title="TomatoGuard-AI",
    page_icon="🌿",
    layout="centered"
)

MODEL_PATH = "tomato_disease_model_v2.keras"
CLASS_PATH = "class_names_v2.json"

@st.cache_resource
def load_model():
    return tf.keras.models.load_model(MODEL_PATH)

@st.cache_data
def load_classes():
    with open(CLASS_PATH, "r") as f:
        return json.load(f)

st.title("🌿 TomatoGuard-AI")
st.subheader("AI-Based Crop Disease Detection and Prediction System")
st.write("Upload a tomato leaf image to predict its disease.")

uploaded_file = st.file_uploader(
    "Choose a leaf image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded leaf image", use_container_width=True)

    if st.button("Predict Disease"):
        with st.spinner("Analyzing leaf image..."):
            model = load_model()
            class_names = load_classes()

            resized = image.resize((128, 128))
            img_array = np.array(resized, dtype=np.float32)
            img_array = np.expand_dims(img_array, axis=0)

            predictions = model.predict(img_array, verbose=0)[0]
            top_index = int(np.argmax(predictions))

            disease = class_names[top_index]
            confidence = float(predictions[top_index]) * 100

        st.success("Prediction completed!")
        st.subheader(f"Predicted Disease: {disease}")
        st.metric("Confidence", f"{confidence:.2f}%")

        st.write("### Top 3 Predictions")
        top_three = np.argsort(predictions)[-3:][::-1]

        for index in top_three:
            st.write(
                f"{class_names[index]}: "
                f"{predictions[index] * 100:.2f}%"
            )

        st.info(
            "This is an AI-based prediction, not a definitive "
            "agricultural diagnosis."
        )
