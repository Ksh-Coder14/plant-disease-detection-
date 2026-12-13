"""Evaluate the saved model on the held-out test split and optional PlantDoc data."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
from sklearn.metrics import (
    accuracy_score, precision_recall_fscore_support, classification_report,
    confusion_matrix, ConfusionMatrixDisplay
)
from config import (
    MODEL_PATH, CLASS_NAMES_PATH, SPLIT_FILE, METRICS_PATH,
    CLASSIFICATION_REPORT_PATH, CONFUSION_MATRIX_PATH,
    PLANTDOC_CLASS_MAP_PATH, BATCH_SIZE
)
from dataset_pipeline import load_class_mapping
from utils import list_labeled_images, load_class_names, load_rgb_image, save_json

def predict_paths(model, paths):
    images = [load_rgb_image(path) for path in paths]
    probs = model.predict(np.asarray(images, dtype=np.float32), batch_size=BATCH_SIZE, verbose=0)
    return np.argmax(probs, axis=1)

def report_for_split(model, paths, labels, class_names, split_name):
    class_to_index = {name: i for i, name in enumerate(class_names)}
    keep = [(p, y) for p, y in zip(paths, labels) if y in class_to_index]
    if not keep:
        raise ValueError(f"No images with labels matching model classes for {split_name}.")
    pths, labs = zip(*keep)
    y_true = np.asarray([class_to_index[x] for x in labs])
    y_pred = predict_paths(model, list(pths))
    present_labels = np.unique(y_true)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=present_labels, average="macro", zero_division=0
    )
    metrics = {
        "dataset": split_name,
        "images_evaluated": len(y_true),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_precision": float(precision),
        "macro_recall": float(recall),
        "macro_f1": float(f1)
    }
    return metrics, y_true, y_pred

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--plantdoc", help="Optional separate PlantDoc folder arranged in class subfolders.")
    parser.add_argument("--skip-plantdoc", action="store_true")
    args = parser.parse_args()

    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model not found: {MODEL_PATH}. Run python train.py first.")
    class_names = load_class_names(CLASS_NAMES_PATH)
    model = tf.keras.models.load_model(MODEL_PATH)

    with open(SPLIT_FILE, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    test_rows = [r for r in rows if r["split"] == "test"]
    internal_paths = [r["path"] for r in test_rows]
    internal_labels = [r["label"] for r in test_rows]
    test_sources = sorted({row.get("source", "unknown") for row in test_rows})
    internal_dataset_name = " + ".join(test_sources) + "/internal test"
    internal, y_true, y_pred = report_for_split(
        model, internal_paths, internal_labels, class_names, internal_dataset_name
    )

    all_metrics = {
        "model": model.name,
        "model_checkpoint_mtime_ns": MODEL_PATH.stat().st_mtime_ns,
        "internal_test": internal,
        "source_test": {},
    }
    report_text = f"{internal_dataset_name.upper()}\n" + classification_report(
        y_true, y_pred, labels=list(range(len(class_names))), target_names=class_names, zero_division=0
    )
    for source in test_sources:
        source_rows = [row for row in test_rows if row.get("source") == source]
        source_metrics, source_true, source_pred = report_for_split(
            model,
            [row["path"] for row in source_rows],
            [row["label"] for row in source_rows],
            class_names,
            f"{source}/test",
        )
        all_metrics["source_test"][source] = source_metrics
        report_text += (
            f"\n\n{source.upper()} TEST SET\n"
            + classification_report(
                source_true,
                source_pred,
                labels=list(range(len(class_names))),
                target_names=class_names,
                zero_division=0,
            )
        )
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(class_names))))
    fig, ax = plt.subplots(figsize=(max(7, len(class_names)), max(6, len(class_names)*0.8)))
    ConfusionMatrixDisplay(cm, display_labels=class_names).plot(ax=ax, xticks_rotation=45, cmap="Greens", colorbar=False)
    ax.set_title(f"{internal_dataset_name} confusion matrix")
    fig.tight_layout(); fig.savefig(CONFUSION_MATRIX_PATH, dpi=160); plt.close(fig)

    if not args.skip_plantdoc and args.plantdoc and Path(args.plantdoc).is_dir():
        plantdoc_path = Path(args.plantdoc)
        if (plantdoc_path / "test").is_dir():
            plantdoc_path = plantdoc_path / "test"
        ext_paths, ext_labels, _ = list_labeled_images(plantdoc_path)
        mapping = (
            load_class_mapping(PLANTDOC_CLASS_MAP_PATH).get("plantdoc", {})
            if PLANTDOC_CLASS_MAP_PATH.exists() else {}
        )
        folded_mapping = {key.casefold(): value for key, value in mapping.items()}
        mapped_labels = [folded_mapping.get(label.casefold(), label) for label in ext_labels]
        valid = [(p, y) for p, y in zip(ext_paths, mapped_labels) if y in class_names]
        if valid:
            ep, el = zip(*valid)
            external, ey_true, ey_pred = report_for_split(model, list(ep), list(el), class_names, "PlantDoc/external")
            all_metrics["plantdoc_external"] = external
            external_labels = np.unique(ey_true)
            report_text += "\n\nPLANTDOC EXTERNAL SET\n" + classification_report(
                ey_true,
                ey_pred,
                labels=external_labels,
                target_names=[class_names[index] for index in external_labels],
                zero_division=0
            )
        else:
            all_metrics["plantdoc_external"] = {
                "status": "not_evaluated",
                "reason": "No PlantDoc class folders mapped to the model's training classes. Edit plantdoc_class_map.json."
            }
    else:
        all_metrics["plantdoc_external"] = {"status": "not_evaluated", "reason": "PlantDoc folder not supplied or evaluation skipped."}

    save_json(all_metrics, METRICS_PATH)
    CLASSIFICATION_REPORT_PATH.write_text(report_text, encoding="utf-8")
    print(json.dumps(all_metrics, indent=2))
    print(f"Saved metrics: {METRICS_PATH}")
    print(f"Saved report: {CLASSIFICATION_REPORT_PATH}")
    print(f"Saved confusion matrix: {CONFUSION_MATRIX_PATH}")

if __name__ == "__main__":
    main()
