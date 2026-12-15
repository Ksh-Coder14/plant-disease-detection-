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
    HIERARCHICAL_MODEL_PATH, HIERARCHICAL_CLASS_NAMES_PATH, PLANT_NAMES_PATH,
    HIERARCHICAL_APPROVAL_PATH,
)
from utils import (
    assess_image_quality,
    load_class_names,
    load_original_rgb,
    load_rgb_image,
    file_sha256,
    checkpoint_matches,
)
from plant_taxonomy import decode_hierarchical_predictions, plant_for_class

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
def load_artifacts(
    model_path, model_modified_ns, classes_path, classes_modified_ns,
    plants_path=None, plants_modified_ns=None,
):
    if not model_path.exists() or not classes_path.exists():
        return None, None, None
    model = tf.keras.models.load_model(model_path)
    classes = load_class_names(classes_path)
    plants = load_class_names(plants_path) if plants_path else None
    return model, classes, plants

@st.cache_data(show_spinner=False)
def cached_file_sha256(path, modified_ns):
    return file_sha256(path)


def load_current_internal_metrics(model_modified_ns, model_sha256):
    if not METRICS_PATH.exists():
        return None
    with METRICS_PATH.open(encoding="utf-8") as f:
        metrics = json.load(f)
    if not checkpoint_matches(
        metrics,
        model_sha256,
        model_modified_ns,
        "model_checkpoint_sha256",
        "model_checkpoint_mtime_ns",
    ):
        return None
    return metrics.get("internal_test")

def is_approved_hierarchical_checkpoint():
    if not (
        HIERARCHICAL_MODEL_PATH.exists()
        and HIERARCHICAL_CLASS_NAMES_PATH.exists()
        and PLANT_NAMES_PATH.exists()
        and HIERARCHICAL_APPROVAL_PATH.exists()
    ):
        return False
    with HIERARCHICAL_APPROVAL_PATH.open(encoding="utf-8") as file:
        approval = json.load(file)
    if not isinstance(approval, dict) or not (
        "checkpoint_sha256" in approval or "checkpoint_mtime_ns" in approval
    ):
        raise ValueError(
            f"Invalid model approval record: {HIERARCHICAL_APPROVAL_PATH}"
        )
    model_modified_ns = HIERARCHICAL_MODEL_PATH.stat().st_mtime_ns
    return checkpoint_matches(
        approval,
        file_sha256(HIERARCHICAL_MODEL_PATH),
        model_modified_ns,
        "checkpoint_sha256",
        "checkpoint_mtime_ns",
    )


st.title("🌿 AI-Based Plant Leaf Disease Detection")
st.caption("EfficientNetB0 → MobileNetV2 • Transfer Learning • Streamlit")
if is_approved_hierarchical_checkpoint():
    active_model_path = HIERARCHICAL_MODEL_PATH
    active_classes_path = HIERARCHICAL_CLASS_NAMES_PATH
    active_plants_path = PLANT_NAMES_PATH
else:
    active_model_path = MODEL_PATH
    active_classes_path = CLASS_NAMES_PATH
    active_plants_path = None
model_mtime = (
    active_model_path.stat().st_mtime_ns if active_model_path.exists() else None
)
model_sha256 = (
    cached_file_sha256(active_model_path, model_mtime)
    if model_mtime is not None else None
)
classes_mtime = (
    active_classes_path.stat().st_mtime_ns if active_classes_path.exists() else None
)
plants_mtime = (
    active_plants_path.stat().st_mtime_ns
    if active_plants_path and active_plants_path.exists() else None
)
model, class_names, plant_names = load_artifacts(
    active_model_path,
    model_mtime,
    active_classes_path,
    classes_mtime,
    active_plants_path,
    plants_mtime,
)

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
    internal_metrics = load_current_internal_metrics(model_mtime, model_sha256)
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
                        outputs = model.predict(batch, verbose=0)
                    if isinstance(outputs, dict) and plant_names:
                        class_probabilities = outputs["class_probabilities"]
                        plant_probabilities = outputs["plant_probabilities"]
                        predicted, predicted_plants, conditional = (
                            decode_hierarchical_predictions(
                                class_probabilities,
                                plant_probabilities,
                                class_names,
                                plant_names,
                            )
                        )
                        best = int(predicted[0])
                        plant_index = int(predicted_plants[0])
                        plant_score = float(plant_probabilities[0, plant_index])
                        class_score = float(conditional[0, best])
                        compatible_indices = [
                            index for index, name in enumerate(class_names)
                            if plant_for_class(name) == plant_names[plant_index]
                        ]
                        ranked = sorted(
                            compatible_indices,
                            key=lambda index: conditional[0, index],
                            reverse=True,
                        )
                        a, b = st.columns(2)
                        a.metric("Plant score", f"{plant_score * 100:.2f}%")
                        b.metric("Class score within plant", f"{class_score * 100:.2f}%")
                        confidence = min(plant_score, class_score)
                        prediction_text = (
                            f"Plant: **{plant_names[plant_index]}**  \n"
                            f"Class: **{class_names[best]}**"
                        )
                    else:
                        probs = outputs[0]
                        ranked = np.argsort(probs)[::-1]
                        best = int(ranked[0])
                        confidence = float(probs[best])
                        st.metric("Model confidence", f"{confidence*100:.2f}%")
                        prediction_text = f"Leading class: **{class_names[best]}**"
                        st.warning(
                            "This is the older flat classifier; it has no separate "
                            "plant-type check. A plant-aware checkpoint will be used "
                            "only after it passes held-out evaluation."
                        )
                    if confidence < 0.20:
                        st.warning(
                            f"Model is uncertain; treat this as a possible candidate, "
                            f"not a diagnosis. {prediction_text}"
                        )
                    else:
                        st.success(prediction_text)
                    if confidence < 0.60:
                        st.warning(
                            "Low model score. The class may be wrong even if the image "
                            "quality is usable; consult an agricultural expert."
                        )
                    st.write("Top predictions")
                    if isinstance(outputs, dict) and plant_names:
                        table = pd.DataFrame({
                            "Class": [class_names[int(i)] for i in ranked[:3]],
                            "Probability": [
                                f"{conditional[0, i] * 100:.2f}%"
                                for i in ranked[:3]
                            ],
                        })
                    else:
                        table = pd.DataFrame({
                            "Class": [class_names[int(i)] for i in ranked[:3]],
                            "Probability": [
                                f"{outputs[0, i] * 100:.2f}%"
                                for i in ranked[:3]
                            ],
                        })
                    st.dataframe(table, hide_index=True, use_container_width=True)
                    st.caption(
                        "Scores are model outputs, not calibrated probabilities or a "
                        "guarantee of diagnosis."
                    )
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
        metrics_are_current = checkpoint_matches(
            metrics,
            model_sha256,
            model_mtime,
            "model_checkpoint_sha256",
            "model_checkpoint_mtime_ns",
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
        training_summary_is_current = checkpoint_matches(
            summary,
            model_sha256,
            model_mtime,
            "checkpoint_sha256",
            "checkpoint_mtime_ns",
        )
    if training_summary_is_current and TRAINING_CURVES_PATH.exists():
        st.image(str(TRAINING_CURVES_PATH), caption="Training and validation curves", use_container_width=True)

else:
    st.subheader("About this project")
    st.write("""
    This application uses EfficientNetB0 and MobileNetV2 for leaf features and
    predicts plant type separately from the combined plant/disease class. The
    disease-class prediction is restricted to the predicted plant to avoid
    impossible cross-plant labels.
    """)
    st.write("**Model:** EfficientNetB0 + MobileNetV2 feature fusion with plant and class heads.")
    st.write("**Input:** RGB plant leaf image.")
    st.write("**Output:** Predicted training class and confidence score.")
    st.write("**Supported classes:** " + ", ".join(class_names))
    st.warning("This is an educational decision-support prototype, not a substitute for laboratory diagnosis or advice from an agricultural specialist.")
