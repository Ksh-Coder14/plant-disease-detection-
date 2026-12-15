"""Optionally adapt the combined classifier to held-out PlantDoc field photos."""
import csv
import json
from pathlib import Path

import numpy as np
import tensorflow as tf

from config import (
    BATCH_SIZE, IMAGE_SIZE, MODEL_PATH, OUTPUT_DIR, SEED, SPLIT_FILE
)
from model import unfreeze_top_layers
from utils import load_class_names, load_rgb_image, save_json

CANDIDATE_PATH = MODEL_PATH.with_name(
    "plant_disease_efficientnetb0_mobilenetv2_field_candidate.keras"
)
REPORT_PATH = OUTPUT_DIR / "plantdoc_adaptation.json"
REPLAY_PER_CLASS = 64
VALIDATION_PER_CLASS = 32
MAX_EPOCHS = 6
AUTOTUNE = tf.data.AUTOTUNE


def read_split(source, split_name, class_to_index):
    paths, labels = [], []
    with SPLIT_FILE.open(newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            if (
                row.get("source") == source
                and row["split"] == split_name
                and row["label"] in class_to_index
            ):
                paths.append(row["path"])
                labels.append(class_to_index[row["label"]])
    return paths, labels


def make_dataset(paths, labels, training=False):
    dataset = tf.data.Dataset.from_tensor_slices(
        (np.asarray(paths), np.asarray(labels, dtype=np.int32))
    )

    def load_image(path, label):
        image = tf.io.read_file(path)
        image = tf.io.decode_image(image, channels=3, expand_animations=False)
        image.set_shape([None, None, 3])
        image = tf.image.resize(image, IMAGE_SIZE)
        return tf.cast(image, tf.float32), label

    dataset = dataset.map(load_image, num_parallel_calls=AUTOTUNE)
    if training:
        dataset = dataset.shuffle(min(len(paths), 2000), seed=SEED, reshuffle_each_iteration=True)
    return dataset.batch(BATCH_SIZE).prefetch(AUTOTUNE)


def sample_by_class(paths, labels, class_names, limit, rng):
    selected_paths, selected_labels = [], []
    for class_index in range(len(class_names)):
        indices = [i for i, label in enumerate(labels) if label == class_index]
        if not indices:
            continue
        chosen = rng.choice(indices, size=min(limit, len(indices)), replace=False)
        selected_paths.extend(paths[i] for i in chosen)
        selected_labels.extend([class_index] * len(chosen))
    if not selected_paths:
        raise ValueError("No FieldPlant replay images overlap the training classes.")
    return selected_paths, selected_labels


def metrics_for(model, paths, labels, class_names):
    images = np.asarray([load_rgb_image(path) for path in paths], dtype=np.float32)
    probabilities = model.predict(images, batch_size=BATCH_SIZE, verbose=0)
    predictions = probabilities.argmax(axis=1)
    labels = np.asarray(labels, dtype=np.int32)
    result = {
        "images": int(len(labels)),
        "accuracy": float(np.mean(predictions == labels)),
        "per_class": {}
    }
    for index, name in enumerate(class_names):
        mask = labels == index
        if np.any(mask):
            result["per_class"][name] = {
                "images": int(mask.sum()),
                "accuracy": float(np.mean(predictions[mask] == labels[mask]))
            }
    return result


def main():
    tf.keras.utils.set_random_seed(SEED)
    class_names = load_class_names(MODEL_PATH.parent / "class_names.json")
    class_to_index = {name: index for index, name in enumerate(class_names)}
    train_field_paths, train_field_labels = read_split(
        "plantdoc", "train", class_to_index
    )
    val_field_paths, val_field_labels = read_split(
        "plantdoc", "validation", class_to_index
    )
    test_paths, test_labels = read_split("plantdoc", "test", class_to_index)
    if not train_field_paths or not val_field_paths or not test_paths:
        raise ValueError(
            "PlantDoc train, validation, and test splits from train.py are required."
        )

    replay_train_paths, replay_train_labels = read_split(
        "fieldplant", "train", class_to_index
    )
    replay_val_paths, replay_val_labels = read_split(
        "fieldplant", "validation", class_to_index
    )
    rng = np.random.default_rng(SEED)
    replay_paths, replay_labels = sample_by_class(
        replay_train_paths, replay_train_labels, class_names, REPLAY_PER_CLASS, rng
    )
    pv_validation_paths, pv_validation_labels = sample_by_class(
        replay_val_paths, replay_val_labels, class_names, VALIDATION_PER_CLASS, rng
    )

    train_paths = replay_paths + train_field_paths
    train_labels = replay_labels + train_field_labels
    validation_paths = pv_validation_paths + val_field_paths
    validation_labels = pv_validation_labels + val_field_labels
    model = tf.keras.models.load_model(MODEL_PATH)
    baseline_test = metrics_for(model, test_paths, test_labels, class_names)
    unfreeze_top_layers(
        model.get_layer("mobilenetv2_classifier"), trainable_layers=10
    )
    unfreeze_top_layers(
        model.get_layer("efficientnetb0_feature_extractor"), trainable_layers=10
    )
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=2e-6),
        loss=tf.keras.losses.SparseCategoricalCrossentropy(),
        metrics=["accuracy"]
    )
    counts = np.bincount(train_labels, minlength=len(class_names))
    class_weights = {
        index: float(len(train_labels) / (len(class_names) * count))
        for index, count in enumerate(counts) if count
    }
    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=2, restore_best_weights=True
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.3, patience=1, min_lr=1e-7
        ),
        tf.keras.callbacks.ModelCheckpoint(
            CANDIDATE_PATH, monitor="val_loss", save_best_only=True
        )
    ]
    history = model.fit(
        make_dataset(train_paths, train_labels, training=True),
        validation_data=make_dataset(validation_paths, validation_labels),
        epochs=MAX_EPOCHS,
        class_weight=class_weights,
        callbacks=callbacks
    )
    adapted = tf.keras.models.load_model(CANDIDATE_PATH)
    report = {
        "method": "Mapped PlantDoc training images plus FieldPlant replay",
        "plantdoc_classes": sorted({
            class_names[index] for index in set(train_field_labels + val_field_labels)
        }),
        "plantdoc_train_images": len(train_field_paths),
        "plantdoc_validation_images": len(val_field_paths),
        "fieldplant_replay_images": len(replay_paths),
        "epochs_completed": len(history.history["loss"]),
        "plantdoc_validation": metrics_for(
            adapted, val_field_paths, val_field_labels, class_names
        ),
        "plantdoc_baseline_test": baseline_test,
        "plantdoc_held_out_test": metrics_for(
            adapted, test_paths, test_labels, class_names
        ),
        "candidate_model": str(CANDIDATE_PATH)
    }
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    save_json(report, REPORT_PATH)
    print(json.dumps(report, indent=2))
    print(f"Candidate saved to: {CANDIDATE_PATH}")
    print(f"Report saved to: {REPORT_PATH}")


if __name__ == "__main__":
    main()
