"""Train MobileNetV2 on an image-folder dataset."""
import argparse
import csv
import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
import matplotlib.pyplot as plt

from config import (
    TRAIN_DATA_DIR, MODEL_PATH, CLASS_NAMES_PATH, SPLIT_FILE, TRAINING_CURVES_PATH,
    IMAGE_SIZE, BATCH_SIZE, SEED, EPOCHS_HEAD, EPOCHS_FINE,
    LEARNING_RATE, FINE_TUNE_LEARNING_RATE, VALIDATION_FRACTION, TEST_FRACTION
)
from utils import list_labeled_images, save_json, ensure_output_dirs
from model import build_model, unfreeze_top_layers

AUTOTUNE = tf.data.AUTOTUNE

def make_dataset(paths, labels, class_to_index, training=False):
    numeric = np.asarray([class_to_index[x] for x in labels], dtype=np.int32)
    ds = tf.data.Dataset.from_tensor_slices((paths, numeric))
    def load(path, label):
        raw = tf.io.read_file(path)
        image = tf.io.decode_image(raw, channels=3, expand_animations=False)
        image.set_shape([None, None, 3])
        image = tf.image.resize(image, IMAGE_SIZE)
        image = tf.cast(image, tf.float32)
        return image, tf.one_hot(label, depth=len(class_to_index))
    ds = ds.map(load, num_parallel_calls=AUTOTUNE)
    if training:
        ds = ds.shuffle(min(len(paths), 2000), seed=SEED, reshuffle_each_iteration=True)
    return ds.batch(BATCH_SIZE).prefetch(AUTOTUNE)

def plot_history(history1, history2, output_path):
    hist = {}
    for key in ("accuracy", "val_accuracy", "loss", "val_loss"):
        hist[key] = list(history1.history.get(key, [])) + list(history2.history.get(key, []))
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(hist["accuracy"], label="Training")
    axes[0].plot(hist["val_accuracy"], label="Validation")
    axes[0].set_title("Accuracy"); axes[0].set_xlabel("Epoch"); axes[0].legend()
    axes[1].plot(hist["loss"], label="Training")
    axes[1].plot(hist["val_loss"], label="Validation")
    axes[1].set_title("Loss"); axes[1].set_xlabel("Epoch"); axes[1].legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=str(TRAIN_DATA_DIR), help="Training dataset folder; one subfolder per class.")
    parser.add_argument("--epochs-head", type=int, default=EPOCHS_HEAD)
    parser.add_argument("--epochs-fine", type=int, default=EPOCHS_FINE)
    parser.add_argument("--no-pretrained", action="store_true", help="Do not download ImageNet weights.")
    args = parser.parse_args()

    ensure_output_dirs()
    tf.keras.utils.set_random_seed(SEED)
    paths, labels, discovered_classes = list_labeled_images(args.data)
    classes = sorted(set(labels.tolist()))
    if len(classes) < 2:
        raise ValueError("Training requires at least two classes.")
    class_to_index = {name: i for i, name in enumerate(classes)}

    train_paths, temp_paths, train_labels, temp_labels = train_test_split(
        paths, labels, test_size=VALIDATION_FRACTION + TEST_FRACTION,
        random_state=SEED, stratify=labels
    )
    relative_test = TEST_FRACTION / (VALIDATION_FRACTION + TEST_FRACTION)
    val_paths, test_paths, val_labels, test_labels = train_test_split(
        temp_paths, temp_labels, test_size=relative_test,
        random_state=SEED, stratify=temp_labels
    )

    with open(SPLIT_FILE, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["path", "label", "split"])
        for split_name, ps, ls in [
            ("train", train_paths, train_labels), ("validation", val_paths, val_labels),
            ("test", test_paths, test_labels)
        ]:
            writer.writerows((p, label, split_name) for p, label in zip(ps, ls))

    save_json(classes, CLASS_NAMES_PATH)
    train_ds = make_dataset(train_paths, train_labels, class_to_index, training=True)
    val_ds = make_dataset(val_paths, val_labels, class_to_index)
    test_ds = make_dataset(test_paths, test_labels, class_to_index)

    weights = compute_class_weight(class_weight="balanced", classes=np.asarray(classes), y=train_labels)
    class_weights = {class_to_index[name]: float(weight) for name, weight in zip(classes, weights)}

    model, base = build_model(len(classes), pretrained=not args.no_pretrained)
    model.compile(optimizer=tf.keras.optimizers.Adam(LEARNING_RATE),
                  loss="categorical_crossentropy", metrics=["accuracy"])
    callbacks = [
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=4, restore_best_weights=True),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.3, patience=2, min_lr=1e-7),
        tf.keras.callbacks.ModelCheckpoint(str(MODEL_PATH), monitor="val_loss", save_best_only=True)
    ]
    h1 = model.fit(train_ds, validation_data=val_ds, epochs=args.epochs_head,
                   class_weight=class_weights, callbacks=callbacks)

    unfreeze_top_layers(base, trainable_layers=30)
    model.compile(optimizer=tf.keras.optimizers.Adam(FINE_TUNE_LEARNING_RATE),
                  loss="categorical_crossentropy", metrics=["accuracy"])
    h2 = model.fit(train_ds, validation_data=val_ds, epochs=args.epochs_fine,
                   class_weight=class_weights, callbacks=callbacks)

    model = tf.keras.models.load_model(MODEL_PATH)
    loss, accuracy = model.evaluate(test_ds, verbose=0)
    print(f"Internal test loss: {loss:.4f}")
    print(f"Internal test accuracy: {accuracy:.4f}")
    plot_history(h1, h2, TRAINING_CURVES_PATH)
    print(f"Saved model: {MODEL_PATH}")
    print(f"Saved class names: {CLASS_NAMES_PATH}")
    print(f"Saved split file: {SPLIT_FILE}")
    print("For detailed metrics, run: python evaluate.py")

if __name__ == "__main__":
    main()
