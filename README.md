# Chest X-Ray Pneumonia Classification

An end-to-end Deep Learning web application built with **Streamlit** and **TensorFlow/Keras** to classify chest X-ray radiographs into **NORMAL** and **PNEUMONIA**, comparing a **CNN trained from scratch** against a **fine-tuned MobileNetV2** model.

🔗 **Live Demo:** `<https://chest-xray-pneumonia-classification-becsqwmvxowy2fc4uyte3n.streamlit.app/>`

## Key Features
- **Model Switching:** Compare predictions from a custom **CNN from Scratch** and **Fine-tuned MobileNetV2** (`.keras` models).
- **Interactive Probability Threshold:** Adjust the pneumonia classification threshold dynamically to observe trade-offs between sensitivity and precision.
- **Sample & Custom Image Inference:** Test the models on built-in sample chest X-ray images or upload external `JPG`/`PNG` radiographs.
- **Probability Breakdown:** Inspect class probabilities for both `NORMAL` and `PNEUMONIA` along with the final prediction.

## Project Structure
```text
chest-xray-pneumonia-classification/
├── models/
│   ├── cnn_from_scratch.keras
│   └── finetuned_mobilenetv2.keras
├── notebook/
│   └── pneumonia_classification.ipynb
├── sample_images/
│   ├── normal_1.jpeg
│   └── pneumonia_1.jpeg
├── app.py
├── requirements.txt
├── .gitignore
└── README.md
```

## Run Locally
1. Clone the repository and navigate into the project directory:
   ```bash
   git clone [https://github.com/faroukmo69/chest-xray-pneumonia-classification.git](https://github.com/faroukmo69/chest-xray-pneumonia-classification.git)
   cd chest-xray-pneumonia-classification
   ```
2. Install the required dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Run the Streamlit app:
   ```bash
   streamlit run app.py
   ```

## Notes & Disclaimer
- Predictions on external radiographs outside the training distribution (such as different framing, contrast, or imaging settings) may show lower confidence or variation.
- **Disclaimer:** This project is built for educational and demonstration purposes only and is not intended for medical diagnosis.