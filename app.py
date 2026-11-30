"""Streamlit interface for plant leaf disease classification."""
import json
from pathlib import Path
import numpy as np
import streamlit as st
import tensorflow as tf
import pandas as pd

from config import MODEL_PATH, CLASS_NAMES_PATH, IMAGE_SIZE, METRICS_PATH, CONFUSION_MATRIX_PATH, TRAINING_CURVES_PATH
from utils import load_rgb_image, load_class_names

st.set_page_config(page_title="Plant Disease Detection", page_icon="🌿", layout="wide")

st.markdown("""
<style>
.main {background: #f7faf7;}
.block-container {padding-top: 2rem;}
h1, h2, h3 {color: #174d2a;}
[data-testid="stMetric"] {background: white; padding: 14px; border-radius: 12px;}
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_artifacts(model_modified_ns, classes_modified_ns):
    if not MODEL_PATH.exists() or not CLASS_NAMES_PATH.exists():
        return None, None
    model = tf.keras.models.load_model(MODEL_PATH)
    classes = load_class_names(CLASS_NAMES_PATH)
    return model, classes

def predict(model, image_array):
    batch = np.expand_dims(image_array, axis=0).astype(np.float32)
    probabilities = model.predict(batch, verbose=0)[0]
    order = np.argsort(probabilities)[::-1]
    return [(classes_idx, float(probabilities[classes_idx])) for classes_idx in order]

st.title("🌿 AI-Based Plant Leaf Disease Detection")
st.caption("MobileNetV2 • Transfer Learning • Streamlit")
model_mtime = MODEL_PATH.stat().st_mtime_ns if MODEL_PATH.exists() else None
classes_mtime = CLASS_NAMES_PATH.stat().st_mtime_ns if CLASS_NAMES_PATH.exists() else None
model, class_names = load_artifacts(model_mtime, classes_mtime)

with st.sidebar:
    st.header("Project")
    st.write("Upload a plant leaf photograph to receive a model-based class prediction.")
    page = st.radio("Navigate", ["Disease diagnosis", "Model performance", "About"])

if model is None:
    st.warning("A trained model was not found. Train the model first using `python train.py`.")
    st.code("python train.py\npython evaluate.py\nstreamlit run app.py", language="bash")
    st.stop()

if page == "Disease diagnosis":
    st.subheader("Upload a leaf image")
    uploaded = st.file_uploader("Choose a JPG, JPEG, or PNG image", type=["jpg", "jpeg", "png"])
    if uploaded:
        try:
            image = load_rgb_image(uploaded)
            left, right = st.columns([1, 1])
            with left:
                st.image(image.astype("uint8"), caption="Uploaded leaf image", use_container_width=True)
            with right:
                if st.button("Analyse image", type="primary", use_container_width=True):
                    with st.spinner("Analysing image..."):
                        batch = np.expand_dims(image, axis=0)
                        probs = model.predict(batch, verbose=0)[0]
                        ranked = np.argsort(probs)[::-1]
                        best = int(ranked[0])
                        confidence = float(probs[best])
                    st.success(f"Predicted class: **{class_names[best]}**")
                    st.metric("Model confidence", f"{confidence*100:.2f}%")
                    if confidence < 0.60:
                        st.warning("Low-confidence prediction. Try a clearer image or consult an agricultural expert.")
                    st.write("Top predictions")
                    table = pd.DataFrame({
                        "Class": [class_names[int(i)] for i in ranked[:3]],
                        "Probability": [f"{probs[i]*100:.2f}%" for i in ranked[:3]]
                    })
                    st.dataframe(table, hide_index=True, use_container_width=True)
                    st.caption("Confidence is the model's predicted probability, not a guarantee of diagnosis.")
        except ValueError as exc:
            st.error(str(exc))
    else:
        st.info("For best results, use a clear, well-lit image with the leaf visible.")

elif page == "Model performance":
    st.subheader("Evaluation results")
    if METRICS_PATH.exists():
        with METRICS_PATH.open(encoding="utf-8") as f:
            metrics = json.load(f)
        internal = metrics.get("internal_test", {})
        if "accuracy" in internal:
            a, b, c, d = st.columns(4)
            a.metric("Accuracy", f"{internal['accuracy']*100:.2f}%")
            b.metric("Macro precision", f"{internal['macro_precision']*100:.2f}%")
            c.metric("Macro recall", f"{internal['macro_recall']*100:.2f}%")
            d.metric("Macro F1", f"{internal['macro_f1']*100:.2f}%")
        field_test = metrics.get("plantdoc_external", {})
        if "accuracy" in field_test:
            st.subheader("Field-photo test (PlantDoc)")
            st.metric(
                "Accuracy",
                f"{field_test['accuracy']*100:.1f}%",
                help=f"{field_test.get('images_evaluated', 0)} held-out PlantDoc grape images"
            )
            st.caption(
                "This small external test is separate from PlantVillage; it indicates "
                "field-photo performance, not a guarantee of diagnosis."
            )
        st.json(metrics)
    else:
        st.info("No evaluation metrics found. Run `python evaluate.py` after training.")
    if CONFUSION_MATRIX_PATH.exists():
        st.image(str(CONFUSION_MATRIX_PATH), caption="Internal test confusion matrix", use_container_width=True)
    if TRAINING_CURVES_PATH.exists():
        st.image(str(TRAINING_CURVES_PATH), caption="Training and validation curves", use_container_width=True)

else:
    st.subheader("About this project")
    st.write("""
    This application demonstrates plant leaf image classification using MobileNetV2
    and transfer learning. A user uploads a leaf image, the application resizes it
    to 224 × 224 pixels, and the trained model predicts one of the classes learned
    from the training dataset.
    """)
    st.write("**Model:** MobileNetV2 with an ImageNet-pretrained feature extractor.")
    st.write("**Input:** RGB plant leaf image.")
    st.write("**Output:** Predicted training class and confidence score.")
    st.write("**Supported classes:** " + ", ".join(class_names))
    st.warning("This is an educational decision-support prototype, not a substitute for laboratory diagnosis or advice from an agricultural specialist.")
