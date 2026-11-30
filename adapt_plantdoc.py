"""Adapt the PlantVillage classifier to grape field photos with replay training."""
import csv
import json
from pathlib import Path

import numpy as np
import tensorflow as tf

from config import (
    BATCH_SIZE, IMAGE_SIZE, MODEL_PATH, OUTPUT_DIR, PLANTDOC_DIR, SEED,
    SPLIT_FILE, TRAIN_DATA_DIR
)
from model import unfreeze_top_layers
from utils import load_class_names, load_rgb_image, save_json

PLANTDOC_SOURCE = PLANTDOC_DIR.parent / "plantdoc-source" / "PlantDoc-Dataset-master"
CLASS_MAP_PATH = Path(__file__).resolve().parent / "plantdoc_class_map.json"
CANDIDATE_PATH = MODEL_PATH.with_name("plant_disease_mobilenetv2_field_candidate.keras")
REPORT_PATH = OUTPUT_DIR / "plantdoc_adaptation.json"
REPLAY_PER_CLASS = 64
VALIDATION_PER_CLASS = 32
MAX_EPOCHS = 6
AUTOTUNE = tf.data.AUTOTUNE


def image_paths(folder):
    extensions = {".jpg", ".jpeg", ".png", ".bmp"}
    return sorted(
        path for path in Path(folder).rglob("*")
        if path.is_file() and path.suffix.lower() in extensions
    )


def read_plantdoc(split, mapping, class_to_index):
    paths, labels = [], []
    split_dir = PLANTDOC_SOURCE / split
    if not split_dir.is_dir():
        raise FileNotFoundError(f"PlantDoc split not found: {split_dir}")
    for folder in sorted(path for path in split_dir.iterdir() if path.is_dir()):
        target = mapping.get(folder.name)
        if target not in class_to_index:
            continue
        for path in image_paths(folder):
            paths.append(str(path))
            labels.append(class_to_index[target])
    return paths, labels


def read_plantvillage_split(split_name):
    paths, labels = [], []
    with SPLIT_FILE.open(newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            if row["split"] == split_name:
                paths.append(row["path"])
                labels.append(row["label"])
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
    for class_index, class_name in enumerate(class_names):
        indices = [i for i, label in enumerate(labels) if label == class_name]
        if not indices:
            raise ValueError(f"No replay images found for class {class_name}.")
        chosen = rng.choice(indices, size=min(limit, len(indices)), replace=False)
        selected_paths.extend(paths[i] for i in chosen)
        selected_labels.extend([class_index] * len(chosen))
    return selected_paths, selected_labels


def split_field_validation(paths, labels):
    rng = np.random.default_rng(SEED)
    training_paths, training_labels = [], []
    validation_paths, validation_labels = [], []
    for label in sorted(set(labels)):
        indices = [i for i, value in enumerate(labels) if value == label]
        rng.shuffle(indices)
        validation_count = max(1, round(len(indices) * 0.2))
        held_out = set(indices[:validation_count])
        for index in indices:
            if index in held_out:
                validation_paths.append(paths[index])
                validation_labels.append(label)
            else:
                training_paths.append(paths[index])
                training_labels.append(label)
    return training_paths, training_labels, validation_paths, validation_labels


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
    with CLASS_MAP_PATH.open(encoding="utf-8") as file:
        mapping = json.load(file)
    field_paths, field_labels = read_plantdoc("train", mapping, class_to_index)
    test_paths, test_labels = read_plantdoc("test", mapping, class_to_index)
    if not field_paths or not test_paths:
        raise ValueError("Mapped PlantDoc training and test images are both required.")

    train_field_paths, train_field_labels, val_field_paths, val_field_labels = (
        split_field_validation(field_paths, field_labels)
    )
    pv_train_paths, pv_train_names = read_plantvillage_split("train")
    pv_val_paths, pv_val_names = read_plantvillage_split("validation")
    rng = np.random.default_rng(SEED)
    replay_paths, replay_labels = sample_by_class(
        pv_train_paths, pv_train_names, class_names, REPLAY_PER_CLASS, rng
    )
    pv_validation_paths, pv_validation_labels = sample_by_class(
        pv_val_paths, pv_val_names, class_names, VALIDATION_PER_CLASS, rng
    )

    train_paths = replay_paths + train_field_paths
    train_labels = replay_labels + train_field_labels
    validation_paths = pv_validation_paths + val_field_paths
    validation_labels = pv_validation_labels + val_field_labels
    model = tf.keras.models.load_model(MODEL_PATH)
    baseline_test = metrics_for(model, test_paths, test_labels, class_names)
    base = next(
        layer for layer in model.layers
        if isinstance(layer, tf.keras.Model) and layer.name.startswith("mobilenetv2")
    )
    unfreeze_top_layers(base, trainable_layers=10)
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
        "method": "PlantDoc grape training images plus balanced PlantVillage replay",
        "plantdoc_classes": sorted(set(mapping.values())),
        "plantdoc_train_images": len(train_field_paths),
        "plantdoc_validation_images": len(val_field_paths),
        "plantvillage_replay_images": len(replay_paths),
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
