
from flask import Flask, render_template, request
import tensorflow as tf
import numpy as np
import json
import os
import uuid
from PIL import Image
from werkzeug.utils import secure_filename

app = Flask(__name__)

# Create upload folder
UPLOAD_FOLDER = "static/uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# Load corrected CNN model
model = tf.keras.models.load_model("tomato_disease_model_v2.keras")

# Load updated class names
with open("class_names_v2.json", "r") as f:
    class_names = json.load(f)


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():

    # Check uploaded file
    if "file" not in request.files:
        return "No image uploaded"

    file = request.files["file"]

    if file.filename == "":
        return "Please select an image"

    # Check file extension
    filename = secure_filename(file.filename)
    extension = os.path.splitext(filename)[1].lower()

    if extension not in [".jpg", ".jpeg", ".png"]:
        return "Please upload a JPG or PNG image"

    # Save uploaded image
    saved_filename = str(uuid.uuid4()) + extension
    image_path = os.path.join(UPLOAD_FOLDER, saved_filename)
    file.save(image_path)

    # Prepare image for prediction
    image = Image.open(image_path).convert("RGB")
    image = image.resize((128, 128))

    image_array = np.array(image)
    image_array = np.expand_dims(image_array, axis=0)

    # Predict disease
    predictions = model.predict(image_array, verbose=0)

    # Get top 3 predictions
    top_indices = np.argsort(predictions[0])[::-1][:3]

    top_predictions = []

    for i in top_indices:
        top_predictions.append({
            "disease": class_names[i],
            "confidence": round(
                float(predictions[0][i]) * 100, 2
            )
        })

    # Best prediction
    disease = top_predictions[0]["disease"]
    confidence = top_predictions[0]["confidence"]

    # Print top 3 predictions in PowerShell
    print("\nTOP 3 PREDICTIONS:")

    for item in top_predictions:
        print(
            f"{item['disease']}: "
            f"{item['confidence']}%"
        )

    # Display result page
    return render_template(
        "result.html",
        disease=disease,
        confidence=confidence,
        top_predictions=top_predictions,
        image_path="/" + image_path.replace("\\", "/")
    )


if __name__ == "__main__":
    app.run(debug=True)
