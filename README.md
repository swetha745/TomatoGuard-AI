# 🌿 TomatoGuard-AI
### AI-Based Crop Disease Detection and Prediction System

**TomatoGuard-AI** is an AI-powered web application that detects and predicts tomato leaf diseases using Deep Learning and Convolutional Neural Networks (CNN).

Users can upload an image of a tomato leaf and receive a predicted disease name, confidence score, and top three prediction results.

## 🚀 Live Demo

**Website:** https://tomatoguard-ai.streamlit.app/

## 🎯 Project Objectives

- Detect tomato leaf diseases using artificial intelligence.
- Classify uploaded leaf images into disease categories.
- Display prediction results with confidence percentages.
- Provide an easy-to-use web interface.
- Support early identification of potential crop diseases.

## 🧠 Technologies Used

| Technology | Purpose |
|---|---|
| Python | Programming language |
| TensorFlow | Deep Learning framework |
| CNN | Image classification |
| NumPy | Numerical operations |
| Pillow | Image processing |
| Streamlit | Web application interface |
| Flask | Local web application |
| HTML/CSS | Web interface |
| Git & GitHub | Version control and source code hosting |

## 📊 Dataset

The project uses the **PlantVillage dataset**, obtained from Kaggle.

Dataset: https://www.kaggle.com/datasets/emmarex/plantdisease

The model focuses on 10 tomato leaf categories:

1. Bacterial Spot
2. Early Blight
3. Late Blight
4. Leaf Mold
5. Septoria Leaf Spot
6. Spider Mites
7. Target Spot
8. Tomato Yellow Leaf Curl Virus
9. Tomato Mosaic Virus
10. Healthy

## ⚙️ Model Architecture

A Convolutional Neural Network (CNN) is used for image classification.

The model includes:
- Image rescaling and preprocessing
- Convolutional layers
- ReLU activation
- Pooling layers
- Dropout
- Dense classification layer
- Softmax output for disease prediction

**Reported validation accuracy: 99.66%**

This is the validation result from the training experiment, not a guarantee of accuracy on real-world images.

## 🔄 Working Process

1. User uploads a tomato leaf image.
2. The image is resized to 128 × 128 pixels.
3. The trained CNN model processes the image.
4. The model predicts the most likely disease category.
5. The application displays the disease name, confidence score, and top three predictions.

## 📁 Project Structure

```text
TomatoGuard-AI/
│
├── app.py
├── streamlit_app.py
├── tomato_disease_model_v2.keras
├── class_names_v2.json
├── requirements.txt
├── .gitignore
├── .python-version
│
├── templates/
│   ├── index.html
│   └── result.html
│
└── static/
    └── uploads/
```

## 💻 Run Locally

**1. Clone the repository**

```bash
git clone https://github.com/swetha745/TomatoGuard-AI.git
```

**2. Navigate to the project folder**

```bash
cd TomatoGuard-AI
```

**3. Create and activate a virtual environment**

```bash
python -m venv venv
```

Windows:

```bash
venv\Scripts\activate
```

**4. Install dependencies**

```bash
pip install -r requirements.txt
```

**5. Run the Streamlit application**

```bash
streamlit run streamlit_app.py
```

Alternatively, to run the Flask application locally:

```bash
python app.py
```

## 🌱 Future Enhancements

- Support for additional crop varieties.
- Improve prediction performance on real-world leaf images.
- Add more disease information and prevention guidance.
- Maintain prediction history.
- Develop a mobile-friendly application.

## ⚠️ Disclaimer

TomatoGuard-AI provides AI-based predictions for educational and informational purposes. Predictions are not a substitute for professional agricultural diagnosis.

## 👩‍💻 Project Information

**Project Name:** TomatoGuard-AI

**Domain:** Artificial Intelligence and Machine Learning

**Subdomain:** Deep Learning and Computer Vision

**Application Area:** Smart Agriculture

**Developer:** Swetha

## 🔗 Project Links

- **Live Application:** https://tomatoguard-ai.streamlit.app/
- **GitHub Repository:** https://github.com/swetha745/TomatoGuard-AI
