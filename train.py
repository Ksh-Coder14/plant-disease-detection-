"""Train the EfficientNetB0 -> MobileNetV2 model on FieldPlant and PlantDoc."""
import argparse
import csv
import json

import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

from config import (
    FIELDPLANT_DIR, MODEL_PATH, CLASS_NAMES_PATH, SPLIT_FILE,
    TRAINING_CURVES_PATH, IMAGE_SIZE, BATCH_SIZE, SEED, EPOCHS_HEAD,
    EPOCHS_FINE, LEARNING_RATE, FINE_TUNE_LEARNING_RATE,
    PLANTDOC_DIR, PLANTDOC_CLASS_MAP_PATH,
    TRAINING_SUMMARY_PATH,
)
from dataset_pipeline import load_class_mapping, load_combined_splits
from utils import save_json, ensure_output_dirs, load_class_names
from model import build_model, unfreeze_top_layers

AUTOTUNE = tf.data.AUTOTUNE


def make_balanced_record_dataset(records, class_to_index):
    """Sample classes uniformly, with replacement for underrepresented classes."""
    records_by_label = {}
    for record in records:
        records_by_label.setdefault(record["label"], []).append(record)
    if set(records_by_label) != set(class_to_index):
        raise ValueError("Training records must contain every configured class.")

    class_datasets = []
    for label in sorted(class_to_index, key=class_to_index.get):
        class_records = records_by_label[label]
        paths = [record["path"] for record in class_records]
        labels = np.full(len(paths), class_to_index[label], dtype=np.int32)
        class_datasets.append(
            tf.data.Dataset.from_tensor_slices((paths, labels))
            .shuffle(
                len(paths),
                seed=SEED,
                reshuffle_each_iteration=True,
            )
            .repeat()
        )
    return tf.data.Dataset.sample_from_datasets(
        class_datasets,
        seed=SEED,
        stop_on_empty_dataset=False,
    )


def make_dataset(records, class_to_index, training=False):
    if training:
        dataset = make_balanced_record_dataset(records, class_to_index)
        dataset = dataset.take(len(records))
    else:
        paths = [record["path"] for record in records]
        labels = np.asarray(
            [class_to_index[record["label"]] for record in records], dtype=np.int32
        )
        dataset = tf.data.Dataset.from_tensor_slices((paths, labels))

    def load(path, label):
        raw = tf.io.read_file(path)
        image = tf.io.decode_image(raw, channels=3, expand_animations=False)
        image.set_shape([None, None, 3])
        image = tf.image.resize(image, IMAGE_SIZE)
        return tf.cast(image, tf.float32), label

    dataset = dataset.map(load, num_parallel_calls=AUTOTUNE)
    return dataset.batch(BATCH_SIZE).prefetch(AUTOTUNE)


def plot_history(history1, history2, output_path):
    history = {}
    for key in ("accuracy", "val_accuracy", "loss", "val_loss"):
        history[key] = (
            list(history1.history.get(key, []))
            + list(history2.history.get(key, []))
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

    if args.resume:
        if not MODEL_PATH.is_file():
            raise FileNotFoundError(f"Cannot resume; model checkpoint not found: {MODEL_PATH}")
        if not CLASS_NAMES_PATH.is_file():
            raise FileNotFoundError(
                f"Cannot resume; class labels not found: {CLASS_NAMES_PATH}"
            )
        if load_class_names(CLASS_NAMES_PATH) != classes:
            raise ValueError(
                "Cannot resume because the dataset class order differs from the "
                "checkpoint's saved class names."
            )
        prior_summary = (
            json.loads(TRAINING_SUMMARY_PATH.read_text(encoding="utf-8"))
            if TRAINING_SUMMARY_PATH.is_file() else {}
        )
    else:
        prior_summary = {}

    with open(SPLIT_FILE, "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["path", "label", "source", "split"])
        for split_name in ("train", "validation", "test"):
            for record in splits[split_name]:
                writer.writerow([
                    record["path"], record["label"], record["source"], split_name
                ])
    if not args.resume:
        save_json(classes, CLASS_NAMES_PATH)

    train_ds = make_dataset(splits["train"], class_to_index, training=True)
    val_ds = make_dataset(splits["validation"], class_to_index)
    test_ds = make_dataset(splits["test"], class_to_index)
    use_pretrained = not args.no_pretrained
    model, feature_extractor, classifier_backbone = build_model(
        len(classes), pretrained=use_pretrained
    )
    if use_pretrained:
        unfreeze_top_layers(
            classifier_backbone,
            trainable_layers=len(classifier_backbone.layers),
            freeze_batch_norm=True,
        )
    if args.resume:
        previous = tf.keras.models.load_model(MODEL_PATH)
        if previous.name != model.name or previous.output_shape != model.output_shape:
            raise ValueError(
                f"Checkpoint architecture does not match the current model: {MODEL_PATH}"
            )
        model.set_weights(previous.get_weights())

    model.compile(
        optimizer=tf.keras.optimizers.Adam(LEARNING_RATE),
        loss=tf.keras.losses.SparseCategoricalCrossentropy(
            from_logits=False,
            ignore_class=None,
        ),
        metrics=["accuracy"],
    )
    initial_val_loss = (
        float(model.evaluate(val_ds, verbose=0)[0]) if args.resume else None
    )
    head_callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=4, restore_best_weights=True
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.3, patience=2, min_lr=1e-7
        ),
        tf.keras.callbacks.ModelCheckpoint(
            str(MODEL_PATH),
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
    )

    unfreeze_top_layers(
        classifier_backbone,
        trainable_layers=len(classifier_backbone.layers),
        freeze_batch_norm=use_pretrained,
    )
    unfreeze_top_layers(
        feature_extractor,
        trainable_layers=20,
        freeze_batch_norm=use_pretrained,
    )
    model.compile(
        optimizer=tf.keras.optimizers.Adam(FINE_TUNE_LEARNING_RATE),
        loss=tf.keras.losses.SparseCategoricalCrossentropy(),
        metrics=["accuracy"],
    )
    fine_tune_callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=4, restore_best_weights=True
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.3, patience=2, min_lr=1e-7
        ),
        tf.keras.callbacks.ModelCheckpoint(
            str(MODEL_PATH),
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
    )

    model = tf.keras.models.load_model(MODEL_PATH)
    test_loss, test_accuracy = model.evaluate(test_ds, verbose=0)
    summary = {
        "model": model.name,
        "classes": classes,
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
        "test_loss": float(test_loss),
        "test_accuracy": float(test_accuracy),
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
        "checkpoint": str(MODEL_PATH),
        "checkpoint_mtime_ns": MODEL_PATH.stat().st_mtime_ns,
    }
    save_json(summary, TRAINING_SUMMARY_PATH)
    plot_history(history_head, history_fine, TRAINING_CURVES_PATH)
    print(json.dumps(summary, indent=2))
    print(f"Saved model: {MODEL_PATH}")
    print(f"Saved class names: {CLASS_NAMES_PATH}")
    print(f"Saved split file: {SPLIT_FILE}")


if __name__ == "__main__":
    main()
