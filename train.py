"""Train the EfficientNetB0 -> MobileNetV2 model on FieldPlant and PlantDoc."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

from config import (
    FIELDPLANT_DIR, MODEL_PATH, CLASS_NAMES_PATH, SPLIT_FILE,
    TRAINING_CURVES_PATH, IMAGE_SIZE, BATCH_SIZE, SEED, EPOCHS_HEAD,
    EPOCHS_FINE, LEARNING_RATE, FINE_TUNE_LEARNING_RATE,
    PLANTDOC_DIR, PLANTDOC_CLASS_MAP_PATH,
    TRAINING_SUMMARY_PATH, HIERARCHICAL_MODEL_PATH,
    HIERARCHICAL_CLASS_NAMES_PATH, PLANT_NAMES_PATH,
)
from dataset_pipeline import load_class_mapping, load_combined_splits
from utils import ensure_output_dirs, file_sha256, load_class_names, save_json
from model import build_model, unfreeze_top_layers
from plant_taxonomy import (
    decode_hierarchical_predictions,
    plant_for_class,
    plant_names_for_classes,
)

AUTOTUNE = tf.data.AUTOTUNE


def make_balanced_record_dataset(
    records, class_to_index, class_to_plant=None, plant_to_index=None
):
    """Sample combined plant/disease classes uniformly."""
    records_by_label = {}
    for record in records:
        records_by_label.setdefault(record["label"], []).append(record)
    if set(records_by_label) != set(class_to_index):
        raise ValueError("Training records must contain every configured class.")

    class_to_plant = class_to_plant or {
        label: label for label in class_to_index
    }
    if set(class_to_plant) != set(class_to_index):
        raise ValueError("Every training class must have a plant mapping.")
    plant_names = sorted(set(class_to_plant.values()), key=str.casefold)
    if plant_to_index is None:
        plant_to_index = {name: index for index, name in enumerate(plant_names)}
    if set(plant_to_index) != set(plant_names):
        raise ValueError("Plant index mapping does not match training classes.")

    classes_per_plant = {
        plant: sum(value == plant for value in class_to_plant.values())
        for plant in plant_names
    }
    class_datasets = []
    sampling_weights = []
    for label in sorted(class_to_index, key=class_to_index.get):
        class_records = records_by_label[label]
        paths = [record["path"] for record in class_records]
        class_labels = np.full(
            len(paths), class_to_index[label], dtype=np.int32
        )
        plant_labels = np.full(
            len(paths), plant_to_index[class_to_plant[label]], dtype=np.int32
        )
        class_loss_weights = np.ones(len(paths), dtype=np.float32)
        plant_loss_weight = len(class_to_index) / (
            len(plant_names) * classes_per_plant[class_to_plant[label]]
        )
        plant_loss_weights = np.full(
            len(paths), plant_loss_weight, dtype=np.float32
        )
        class_datasets.append(
            tf.data.Dataset.from_tensor_slices(
                (
                    paths,
                    class_labels,
                    plant_labels,
                    class_loss_weights,
                    plant_loss_weights,
                )
            )
            .shuffle(
                len(paths),
                seed=SEED,
                reshuffle_each_iteration=True,
            )
            .repeat()
        )
        sampling_weights.append(1.0 / len(class_to_index))
    return tf.data.Dataset.sample_from_datasets(
        class_datasets,
        weights=sampling_weights,
        seed=SEED,
        stop_on_empty_dataset=False,
    )


def make_dataset(
    records, class_to_index, plant_to_index, class_to_plant, training=False
):
    if training:
        dataset = make_balanced_record_dataset(
            records, class_to_index, class_to_plant, plant_to_index
        )
        dataset = dataset.take(len(records))
    else:
        paths = [record["path"] for record in records]
        class_labels = np.asarray(
            [class_to_index[record["label"]] for record in records], dtype=np.int32
        )
        plant_labels = np.asarray(
            [
                plant_to_index[class_to_plant[record["label"]]]
                for record in records
            ],
            dtype=np.int32,
        )
        class_loss_weights = np.ones(len(paths), dtype=np.float32)
        plant_loss_weights = np.ones(len(paths), dtype=np.float32)
        dataset = tf.data.Dataset.from_tensor_slices(
            (
                paths,
                class_labels,
                plant_labels,
                class_loss_weights,
                plant_loss_weights,
            )
        )

    def load(
        path, class_label, plant_label, class_loss_weight, plant_loss_weight
    ):
        raw = tf.io.read_file(path)
        image = tf.io.decode_image(raw, channels=3, expand_animations=False)
        image.set_shape([None, None, 3])
        image = tf.image.resize(image, IMAGE_SIZE)
        return (
            tf.cast(image, tf.float32),
            {
                "class_probabilities": class_label,
                "plant_probabilities": plant_label,
            },
            {
                "class_probabilities": class_loss_weight,
                "plant_probabilities": plant_loss_weight,
            },
        )

    dataset = dataset.map(load, num_parallel_calls=AUTOTUNE)
    return dataset.batch(BATCH_SIZE).prefetch(AUTOTUNE)


def plot_history(history1, history2, output_path):
    history = {}
    for key in ("loss", "val_loss"):
        history[key] = list(history1.history.get(key, [])) + list(
            history2.history.get(key, [])
        )
    for key in ("accuracy", "val_accuracy"):
        prefix = "val_" if key.startswith("val_") else ""
        metric_key = f"{prefix}class_probabilities_accuracy"
        history[key] = list(history1.history.get(metric_key, [])) + list(
            history2.history.get(metric_key, [])
        )
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(history["accuracy"], label="Training")
    axes[0].plot(history["val_accuracy"], label="Validation")
    axes[0].set_title("Accuracy")
    axes[0].set_xlabel("Epoch")
    axes[0].legend()
    axes[1].plot(history["loss"], label="Training")
    axes[1].plot(history["val_loss"], label="Validation")
    axes[1].set_title("Loss")
    axes[1].set_xlabel("Epoch")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def copy_compatible_weights(source, target, class_labels_match):
    """Warm-start matching layers while leaving a mismatched class head fresh."""
    copied_layers = []
    for layer in target.layers:
        if layer.name == "class_probabilities" and not class_labels_match:
            continue
        try:
            source_layer = source.get_layer(layer.name)
        except ValueError:
            continue
        source_weights = source_layer.get_weights()
        target_weights = layer.get_weights()
        if source_weights and [
            weight.shape for weight in source_weights
        ] == [weight.shape for weight in target_weights]:
            layer.set_weights(source_weights)
            copied_layers.append(layer.name)
    if not {
        "efficientnetb0",
        "mobilenetv2_classifier",
    }.issubset(copied_layers):
        raise ValueError(
            "The initialization checkpoint does not match this model's "
            "EfficientNet/MobileNet feature layers."
        )
    return copied_layers


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--sources",
        nargs="+",
        choices=("fieldplant", "plantdoc"),
        default=("fieldplant", "plantdoc"),
        help="Dataset sources to train on (default: fieldplant plantdoc).",
    )
    parser.add_argument("--fieldplant", default=str(FIELDPLANT_DIR))
    parser.add_argument("--plantdoc", default=str(PLANTDOC_DIR))
    parser.add_argument("--class-map", default=str(PLANTDOC_CLASS_MAP_PATH))
    parser.add_argument("--epochs-head", type=int, default=EPOCHS_HEAD)
    parser.add_argument("--epochs-fine", type=int, default=EPOCHS_FINE)
    parser.add_argument(
        "--resume", action="store_true",
        help="Continue from the configured checkpoint after verifying class labels.",
    )
    parser.add_argument(
        "--initialize-from",
        default=str(MODEL_PATH),
        help="Warm-start the hierarchical model from an existing classifier.",
    )
    parser.add_argument(
        "--no-pretrained", action="store_true",
        help="Initialize both backbones randomly instead of using ImageNet weights.",
    )
    args = parser.parse_args()

    ensure_output_dirs()
    tf.keras.utils.set_random_seed(SEED)
    mapping = load_class_mapping(args.class_map)
    source_paths = {
        "fieldplant": args.fieldplant,
        "plantdoc": args.plantdoc,
    }
    splits, classes = load_combined_splits(
        fieldplant_dir=source_paths["fieldplant"] if "fieldplant" in args.sources else None,
        plantdoc_dir=source_paths["plantdoc"] if "plantdoc" in args.sources else None,
        mapping=mapping,
        seed=SEED,
        sources=args.sources,
    )
    class_to_index = {name: index for index, name in enumerate(classes)}
    plant_names = plant_names_for_classes(classes)
    plant_to_index = {name: index for index, name in enumerate(plant_names)}
    class_to_plant = {name: plant_for_class(name) for name in classes}

    if args.resume:
        if not HIERARCHICAL_MODEL_PATH.is_file():
            raise FileNotFoundError(
                "Cannot resume; model checkpoint not found: "
                f"{HIERARCHICAL_MODEL_PATH}"
            )
        if not HIERARCHICAL_CLASS_NAMES_PATH.is_file():
            raise FileNotFoundError(
                "Cannot resume; class labels not found: "
                f"{HIERARCHICAL_CLASS_NAMES_PATH}"
            )
        if load_class_names(HIERARCHICAL_CLASS_NAMES_PATH) != classes:
            raise ValueError(
                "Cannot resume because the dataset class order differs from the "
                "checkpoint's saved class names."
            )
        if not PLANT_NAMES_PATH.is_file() or load_class_names(PLANT_NAMES_PATH) != plant_names:
            raise ValueError(
                "Cannot resume because the dataset plant order differs from the "
                "checkpoint's saved plant names."
            )
        prior_summary = (
            json.loads(TRAINING_SUMMARY_PATH.read_text(encoding="utf-8"))
            if TRAINING_SUMMARY_PATH.is_file() else {}
        )
    else:
        prior_summary = {}
    if not args.resume:
        save_json(classes, HIERARCHICAL_CLASS_NAMES_PATH)
        save_json(plant_names, PLANT_NAMES_PATH)

    with open(SPLIT_FILE, "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["path", "label", "source", "split"])
        for split_name in ("train", "validation", "test"):
            for record in splits[split_name]:
                writer.writerow([
                    record["path"], record["label"], record["source"], split_name
                ])
    train_ds = make_dataset(
        splits["train"], class_to_index, plant_to_index, class_to_plant,
        training=True,
    )
    val_ds = make_dataset(
        splits["validation"], class_to_index, plant_to_index, class_to_plant
    )
    test_ds = make_dataset(
        splits["test"], class_to_index, plant_to_index, class_to_plant
    )
    initialize_from = Path(args.initialize_from)
    initialize_from_legacy = (
        not args.resume and initialize_from.is_file()
    )
    use_pretrained = not args.no_pretrained and not initialize_from_legacy
    model, feature_extractor, classifier_backbone = build_model(
        len(classes), len(plant_names), pretrained=use_pretrained
    )
    if args.resume:
        previous = tf.keras.models.load_model(HIERARCHICAL_MODEL_PATH)
        if previous.name != model.name or previous.output_shape != model.output_shape:
            raise ValueError(
                "Checkpoint architecture does not match the current model: "
                f"{HIERARCHICAL_MODEL_PATH}"
            )
        model.set_weights(previous.get_weights())
    elif initialize_from_legacy:
        previous = tf.keras.models.load_model(initialize_from)
        prior_labels_match = (
            CLASS_NAMES_PATH.is_file()
            and load_class_names(CLASS_NAMES_PATH) == classes
        )
        copied_layers = copy_compatible_weights(
            previous, model, prior_labels_match
        )
        feature_extractor.trainable = False
        classifier_backbone.trainable = False
        print(
            f"Warm-started {len(copied_layers)} layers from {initialize_from}; "
            f"class labels match: {prior_labels_match}"
        )
    elif use_pretrained:
        unfreeze_top_layers(
            classifier_backbone,
            trainable_layers=len(classifier_backbone.layers),
            freeze_batch_norm=True,
        )

    model.compile(
        optimizer=tf.keras.optimizers.Adam(LEARNING_RATE),
        loss={
            "class_probabilities": tf.keras.losses.SparseCategoricalCrossentropy(),
            "plant_probabilities": tf.keras.losses.SparseCategoricalCrossentropy(),
        },
        loss_weights={"class_probabilities": 1.0, "plant_probabilities": 0.3},
        metrics={
            "class_probabilities": ["accuracy"],
            "plant_probabilities": ["accuracy"],
        },
    )
    model.save(HIERARCHICAL_MODEL_PATH)
    initial_val_loss = float(
        model.evaluate(val_ds, verbose=0, return_dict=True)["loss"]
    )
    head_callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=4, restore_best_weights=True
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.3, patience=2, min_lr=1e-7
        ),
        tf.keras.callbacks.ModelCheckpoint(
            str(HIERARCHICAL_MODEL_PATH),
            monitor="val_loss",
            save_best_only=True,
            initial_value_threshold=initial_val_loss,
        ),
    ]
    history_head = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=args.epochs_head,
        steps_per_epoch=int(np.ceil(len(splits["train"]) / BATCH_SIZE)),
        callbacks=head_callbacks,
        shuffle=False,
        verbose=2,
    )

    unfreeze_top_layers(
        classifier_backbone,
        trainable_layers=len(classifier_backbone.layers),
        freeze_batch_norm=use_pretrained or initialize_from_legacy or args.resume,
    )
    unfreeze_top_layers(
        feature_extractor,
        trainable_layers=20,
        freeze_batch_norm=use_pretrained or initialize_from_legacy or args.resume,
    )
    model.compile(
        optimizer=tf.keras.optimizers.Adam(FINE_TUNE_LEARNING_RATE),
        loss={
            "class_probabilities": tf.keras.losses.SparseCategoricalCrossentropy(),
            "plant_probabilities": tf.keras.losses.SparseCategoricalCrossentropy(),
        },
        loss_weights={"class_probabilities": 1.0, "plant_probabilities": 0.3},
        metrics={
            "class_probabilities": ["accuracy"],
            "plant_probabilities": ["accuracy"],
        },
    )
    fine_tune_callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=4, restore_best_weights=True
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.3, patience=2, min_lr=1e-7
        ),
        tf.keras.callbacks.ModelCheckpoint(
            str(HIERARCHICAL_MODEL_PATH),
            monitor="val_loss",
            save_best_only=True,
            initial_value_threshold=min(history_head.history["val_loss"]),
        ),
    ]
    history_fine = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=args.epochs_fine,
        steps_per_epoch=int(np.ceil(len(splits["train"]) / BATCH_SIZE)),
        callbacks=fine_tune_callbacks,
        shuffle=False,
        verbose=2,
    )

    model = tf.keras.models.load_model(HIERARCHICAL_MODEL_PATH)
    test_metrics = model.evaluate(test_ds, verbose=0, return_dict=True)
    test_outputs = model.predict(test_ds, verbose=0)
    test_class_probabilities = test_outputs["class_probabilities"]
    test_plant_probabilities = test_outputs["plant_probabilities"]
    test_predictions, test_plant_predictions, _ = decode_hierarchical_predictions(
        test_class_probabilities,
        test_plant_probabilities,
        classes,
        plant_names,
    )
    test_class_targets = np.asarray(
        [class_to_index[row["label"]] for row in splits["test"]]
    )
    test_plant_targets = np.asarray(
        [plant_to_index[class_to_plant[row["label"]]] for row in splits["test"]]
    )
    test_accuracy = float(np.mean(test_predictions == test_class_targets))
    test_plant_accuracy = float(
        np.mean(test_plant_predictions == test_plant_targets)
    )
    raw_class_accuracy = float(
        np.mean(np.argmax(test_class_probabilities, axis=1) == test_class_targets)
    )
    summary = {
        "model": model.name,
        "classes": classes,
        "plants": plant_names,
        "seed": SEED,
        "images_by_split": {
            split: len(records) for split, records in splits.items()
        },
        "images_by_source_and_split": {
            source: {
                split: sum(record["source"] == source for record in records)
                for split, records in splits.items()
            }
            for source in args.sources
        },
        "test_loss": float(test_metrics["loss"]),
        "test_accuracy": float(test_accuracy),
        "test_plant_accuracy": test_plant_accuracy,
        "test_raw_class_accuracy": raw_class_accuracy,
        "head_epochs_completed": (
            int(prior_summary.get("head_epochs_completed", 0))
            + len(history_head.history["loss"])
        ),
        "fine_tune_epochs_completed": (
            int(prior_summary.get("fine_tune_epochs_completed", 0))
            + len(history_fine.history["loss"])
        ),
        "head_epochs_in_this_run": len(history_head.history["loss"]),
        "fine_tune_epochs_in_this_run": len(history_fine.history["loss"]),
        "resumed": args.resume,
        "checkpoint": str(HIERARCHICAL_MODEL_PATH),
        "checkpoint_mtime_ns": HIERARCHICAL_MODEL_PATH.stat().st_mtime_ns,
        "checkpoint_sha256": file_sha256(HIERARCHICAL_MODEL_PATH),
    }
    save_json(summary, TRAINING_SUMMARY_PATH)
    plot_history(history_head, history_fine, TRAINING_CURVES_PATH)
    print(json.dumps(summary, indent=2))
    print(f"Saved model: {HIERARCHICAL_MODEL_PATH}")
    print(f"Saved class names: {HIERARCHICAL_CLASS_NAMES_PATH}")
    print(f"Saved plant names: {PLANT_NAMES_PATH}")
    print(f"Saved split file: {SPLIT_FILE}")


if __name__ == "__main__":
    main()
