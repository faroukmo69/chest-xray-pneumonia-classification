import os
import numpy as np
from PIL import Image
import tensorflow as tf
from tensorflow import keras
import streamlit as st

st.set_page_config(
    page_title="Pneumonia X-Ray Classifier",
    page_icon="🩺",
    layout="centered",
)

IMG_SIZE = (180, 180)
CLASS_NAMES = ["NORMAL", "PNEUMONIA"]

MODEL_PATHS = {
    "Fine-tuned MobileNetV2": "models/finetuned_mobilenetv2.keras",
    "CNN from Scratch": "models/cnn_from_scratch.keras",
}

@st.cache_resource
def load_trained_model(model_path):
    return keras.models.load_model(model_path, compile=False)

def prepare_image(pil_img):
    img = pil_img.convert("RGB").resize(IMG_SIZE)
    arr = keras.utils.img_to_array(img)
    return np.expand_dims(arr, axis=0)

st.title("Chest X-Ray Pneumonia Classification")
st.write("Compare a CNN trained from scratch against a fine-tuned MobileNetV2 model on chest X-ray images.")

selected_model_name = st.selectbox("Choose Model", list(MODEL_PATHS.keys()))
model_path = MODEL_PATHS[selected_model_name]

if not os.path.exists(model_path):
    st.error(f"Model file not found at `{model_path}`. Place the `.keras` file inside `models/` first.")
    st.stop()

model = load_trained_model(model_path)
threshold = st.slider("Pneumonia Probability Threshold", min_value=0.10, max_value=0.90, value=0.50, step=0.05)

sample_dir = "sample_images"
sample_files = sorted([
    f for f in os.listdir(sample_dir)
    if f.lower().endswith((".jpg", ".jpeg", ".png"))
]) if os.path.exists(sample_dir) else []

source_mode = st.radio("Image Source", ["Upload X-Ray Image", "Use Sample Image"], horizontal=True)

pil_image = None
if source_mode == "Upload X-Ray Image":
    uploaded = st.file_uploader("Upload chest X-ray image", type=["jpg", "jpeg", "png"])
    if uploaded is not None:
        pil_image = Image.open(uploaded)
else:
    if sample_files:
        chosen_sample = st.selectbox("Select a sample image", sample_files)
        pil_image = Image.open(os.path.join(sample_dir, chosen_sample))
    else:
        st.info("No images found in `sample_images/`.")

if pil_image is not None:
    st.image(pil_image, caption="Selected X-Ray Image", use_container_width=True)

    if st.button("Predict", type="primary"):
        batch = prepare_image(pil_image)
        probs = model.predict(batch, verbose=0)[0]
        normal_prob = float(probs[0])
        pneumonia_prob = float(probs[1])

        pred_class = "PNEUMONIA" if pneumonia_prob >= threshold else "NORMAL"
        confidence = pneumonia_prob if pred_class == "PNEUMONIA" else normal_prob

        st.subheader(f"Prediction: {pred_class}")
        st.write(f"Confidence (at threshold {threshold:.2f}): **{confidence * 100:.2f}%**")

        col1, col2 = st.columns(2)
        col1.metric("NORMAL Probability", f"{normal_prob * 100:.2f}%")
        col2.metric("PNEUMONIA Probability", f"{pneumonia_prob * 100:.2f}%")