"""Shared image, dataset, and reporting helpers."""
import hashlib
import json
from pathlib import Path
from typing import Iterable
import numpy as np
from PIL import Image, UnidentifiedImageError
from config import ALLOWED_EXTENSIONS, IMAGE_SIZE

def file_sha256(path: Path):
    """Return a content-based SHA-256 fingerprint for a file."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def checkpoint_matches(record, content_sha256, modified_ns, sha_key, mtime_key):
    """Match checkpoint metadata by content, with mtime support for old records."""
    if sha_key in record:
        return record[sha_key] == content_sha256
    return record.get(mtime_key) == modified_ns


def list_labeled_images(dataset_dir: Path):
    """Read an image-folder dataset: dataset_dir/class_name/image.ext."""
    dataset_dir = Path(dataset_dir)
    if not dataset_dir.is_dir():
        raise FileNotFoundError(
            f"Dataset folder not found: {dataset_dir}. Create one subfolder per class."
        )
    class_dirs = sorted(p for p in dataset_dir.iterdir() if p.is_dir() and not p.name.startswith("."))
    if len(class_dirs) < 2:
        raise ValueError(f"Expected at least two class folders in {dataset_dir}.")
    paths, labels = [], []
    for class_dir in class_dirs:
        for path in sorted(class_dir.rglob("*")):
            if path.is_file() and path.suffix.lower() in ALLOWED_EXTENSIONS:
                try:
                    with Image.open(path) as im:
                        im.verify()
                    paths.append(str(path))
                    labels.append(class_dir.name)
                except (UnidentifiedImageError, OSError):
                    print(f"Skipping unreadable image: {path}")
    if not paths:
        raise ValueError(f"No readable images found under {dataset_dir}.")
    return np.asarray(paths), np.asarray(labels), [p.name for p in class_dirs]

def load_rgb_image(image_source, image_size=IMAGE_SIZE):
    """Decode and resize an image using the same TensorFlow path as training."""
    import tensorflow as tf

    try:
        if isinstance(image_source, (str, Path)):
            encoded = tf.io.read_file(str(image_source))
            image = tf.io.decode_image(
                encoded, channels=3, expand_animations=False
            )
        elif isinstance(image_source, Image.Image):
            image = tf.convert_to_tensor(
                np.asarray(image_source.convert("RGB"), dtype=np.uint8)
            )
        elif isinstance(image_source, np.ndarray):
            image = tf.convert_to_tensor(image_source)
        else:
            encoded = (
                image_source.read()
                if hasattr(image_source, "read")
                else image_source
            )
            image = tf.io.decode_image(
                encoded, channels=3, expand_animations=False
            )
        image.set_shape([None, None, 3])
        image = tf.image.resize(image, image_size)
        return image.numpy().astype(np.float32)
    except (tf.errors.OpError, OSError, TypeError, ValueError) as exc:
        raise ValueError("The supplied file is not a valid readable image.") from exc


def load_original_rgb(image_source):
    """Load an image without resizing it for preview and quality inspection."""
    try:
        image = Image.open(image_source).convert("RGB")
        return np.asarray(image, dtype=np.uint8)
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise ValueError("The supplied file is not a valid readable image.") from exc


def assess_image_quality(image_array):
    """Return basic resolution, contrast, brightness, and sharpness diagnostics."""
    image = np.asarray(image_array)
    if image.ndim != 3 or image.shape[2] != 3:
        return {"status": "unknown", "reasons": ["Image format is not RGB."]}

    height, width = image.shape[:2]
    gray = (
        0.299 * image[:, :, 0]
        + 0.587 * image[:, :, 1]
        + 0.114 * image[:, :, 2]
    ).astype(np.float32)
    grad_x = np.diff(gray, axis=1)
    grad_y = np.diff(gray, axis=0)
    edge_strength = (
        float(np.var(grad_x)) + float(np.var(grad_y))
    )
    mean_brightness = float(np.mean(gray))
    contrast = float(np.std(gray))

    reasons = []
    if width < 224 or height < 224:
        reasons.append("Resolution is below 224 × 224.")
    if edge_strength < 90:
        reasons.append("The image appears blurred or has very low edge detail.")
    if contrast < 20:
        reasons.append("The image has low contrast.")
    if mean_brightness < 25:
        reasons.append("The image is too dark.")
    if mean_brightness > 235:
        reasons.append("The image is overexposed.")

    return {
        "status": "good" if not reasons else "review",
        "reasons": reasons,
        "width": width,
        "height": height,
        "edge_strength": round(edge_strength, 2),
        "contrast": round(contrast, 2),
        "mean_brightness": round(mean_brightness, 2),
    }

def save_json(data, path: Path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)

def load_class_names(path: Path):
    with Path(path).open("r", encoding="utf-8") as f:
        names = json.load(f)
    if not isinstance(names, list) or len(names) < 2:
        raise ValueError("class_names.json must contain a list of at least two class names.")
    return names

def ensure_output_dirs():
    from config import MODEL_DIR, OUTPUT_DIR
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
