"""Streamlit interface for plant leaf disease classification."""
import json
from pathlib import Path
import numpy as np
import streamlit as st
import tensorflow as tf
import pandas as pd

from config import (
    MODEL_PATH, CLASS_NAMES_PATH, METRICS_PATH,
    CONFUSION_MATRIX_PATH, TRAINING_CURVES_PATH, TRAINING_SUMMARY_PATH,
)
from utils import (
    assess_image_quality,
    load_class_names,
    load_original_rgb,
    load_rgb_image,
)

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

def load_current_internal_metrics(model_modified_ns):
    if not METRICS_PATH.exists():
        return None
    with METRICS_PATH.open(encoding="utf-8") as f:
        metrics = json.load(f)
    if metrics.get("model_checkpoint_mtime_ns") != model_modified_ns:
        return None
    return metrics.get("internal_test")

def predict(model, image_array):
    batch = np.expand_dims(image_array, axis=0).astype(np.float32)
    probabilities = model.predict(batch, verbose=0)[0]
    order = np.argsort(probabilities)[::-1]
    return [(classes_idx, float(probabilities[classes_idx])) for classes_idx in order]

st.title("🌿 AI-Based Plant Leaf Disease Detection")
st.caption("EfficientNetB0 → MobileNetV2 • Transfer Learning • Streamlit")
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
    internal_metrics = load_current_internal_metrics(model_mtime)
    if internal_metrics is None:
        st.warning(
            "No evaluation results match this checkpoint. Run `python evaluate.py` "
            "before relying on its predictions."
        )
    elif internal_metrics.get("accuracy") is not None:
        accuracy = float(internal_metrics["accuracy"])
        if accuracy < 0.5:
            st.error(
                f"This checkpoint achieved {accuracy:.1%} accuracy on "
                f"{internal_metrics.get('images_evaluated', 0)} held-out combined "
                "dataset images. Do not use its predictions to make plant-health decisions."
            )
    uploaded = st.file_uploader("Choose a JPG, JPEG, or PNG image", type=["jpg", "jpeg", "png"])
    if uploaded:
        try:
            original_image = load_original_rgb(uploaded)
            quality = assess_image_quality(original_image)
            uploaded.seek(0)
            model_image = load_rgb_image(uploaded)
            left, right = st.columns([1, 1])
            with left:
                st.image(
                    original_image,
                    caption=(
                        f"Uploaded leaf image - original "
                        f"{quality['width']} x {quality['height']} pixels"
                    ),
                    use_container_width=True,
                )
                if quality["status"] == "review":
                    st.warning("Image quality review: " + " ".join(quality["reasons"]))
                else:
                    st.caption(
                        f"Resolution, contrast, and edge detail appear usable "
                        f"({quality['width']} x {quality['height']} px)."
                    )
            with right:
                if st.button("Analyse image", type="primary", use_container_width=True):
                    with st.spinner("Analysing image..."):
                        batch = np.expand_dims(model_image, axis=0)
                        probs = model.predict(batch, verbose=0)[0]
                        ranked = np.argsort(probs)[::-1]
                        best = int(ranked[0])
                        confidence = float(probs[best])
                    st.success(f"Predicted class: **{class_names[best]}**")
                    st.metric("Model confidence", f"{confidence*100:.2f}%")
                    if confidence < 0.60:
                        st.warning(
                            "Low-confidence prediction. Review the image quality above "
                            "and consult an agricultural expert."
                        )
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
    metrics_are_current = False
    if METRICS_PATH.exists():
        with METRICS_PATH.open(encoding="utf-8") as f:
            metrics = json.load(f)
        metrics_are_current = (
            metrics.get("model_checkpoint_mtime_ns") == model_mtime
        )
        if metrics_are_current:
            internal = metrics.get("internal_test", {})
            if "accuracy" in internal:
                a, b, c, d = st.columns(4)
                a.metric("Accuracy", f"{internal['accuracy']*100:.2f}%")
                b.metric("Macro precision", f"{internal['macro_precision']*100:.2f}%")
                c.metric("Macro recall", f"{internal['macro_recall']*100:.2f}%")
                d.metric("Macro F1", f"{internal['macro_f1']*100:.2f}%")
            field_test = metrics.get("plantdoc_external", {})
            if "accuracy" in field_test:
                st.subheader("External PlantDoc evaluation")
                st.metric(
                    "Accuracy",
                    f"{field_test['accuracy']*100:.1f}%",
                    help=f"{field_test.get('images_evaluated', 0)} held-out images"
                )
                st.caption(
                    "This external result is dataset-specific and is not a guarantee "
                    "of field reliability."
                )
            st.json(metrics)
        else:
            st.warning("Saved metrics are from a different checkpoint. Run `python evaluate.py` to refresh them.")
    else:
        st.info("No evaluation metrics found. Run `python evaluate.py` after training.")
    if metrics_are_current and CONFUSION_MATRIX_PATH.exists():
        st.image(str(CONFUSION_MATRIX_PATH), caption="Internal test confusion matrix", use_container_width=True)
    training_summary_is_current = False
    if TRAINING_SUMMARY_PATH.exists():
        with TRAINING_SUMMARY_PATH.open(encoding="utf-8") as f:
            summary = json.load(f)
        training_summary_is_current = (
            summary.get("checkpoint_mtime_ns") == model_mtime
        )
    if training_summary_is_current and TRAINING_CURVES_PATH.exists():
        st.image(str(TRAINING_CURVES_PATH), caption="Training and validation curves", use_container_width=True)

else:
    st.subheader("About this project")
    st.write("""
    This application demonstrates plant leaf image classification using an
    EfficientNetB0 feature extractor followed by a MobileNetV2 classifier. A user
    uploads a leaf image, the model resizes it to 224 × 224 pixels, and the trained
    model predicts one of the combined plant/disease classes.
    """)
    st.write("**Model:** EfficientNetB0 feature extraction followed by MobileNetV2 classification.")
    st.write("**Input:** RGB plant leaf image.")
    st.write("**Output:** Predicted training class and confidence score.")
    st.write("**Supported classes:** " + ", ".join(class_names))
    st.warning("This is an educational decision-support prototype, not a substitute for laboratory diagnosis or advice from an agricultural specialist.")
