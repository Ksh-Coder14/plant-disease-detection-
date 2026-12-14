"""Dataset discovery, label normalization, and deterministic source-aware splits."""
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

from config import ALLOWED_EXTENSIONS
from PIL import Image, UnidentifiedImageError

SPLIT_ALIASES = {
    "train": ("train", "training"),
    "validation": ("validation", "valid", "val"),
    "test": ("test", "testing"),
}
FIELDPLANT_CROP_GROUP = re.compile(r"_([0-9a-f]{10})_\d{3}$")


def load_class_mapping(path):
    """Load a legacy flat mapping or a source-keyed mapping JSON file."""
    with Path(path).open(encoding="utf-8") as file:
        mapping = json.load(file)
    if not isinstance(mapping, dict):
        raise ValueError("Class mapping must be a JSON object.")
    if mapping and all(isinstance(value, str) or value is None for value in mapping.values()):
        return {"plantdoc": mapping}
    for source, labels in mapping.items():
        if not isinstance(labels, dict):
            raise ValueError(f"Class mapping for {source!r} must be a JSON object.")
    return mapping


def _label_for(source, raw_label, mapping):
    source_mapping = mapping.get(source, {})
    folded = {str(key).strip().casefold(): value for key, value in source_mapping.items()}
    if raw_label.strip().casefold() not in folded:
        return raw_label.strip()
    canonical = folded[raw_label.strip().casefold()]
    if canonical is None or not str(canonical).strip():
        return None
    return str(canonical).strip()


def _collect_folder(folder, source, mapping):
    if not folder.is_dir():
        raise FileNotFoundError(f"Dataset split folder not found: {folder}")
    records = []
    class_dirs = sorted(
        path for path in folder.iterdir()
        if path.is_dir() and not path.name.startswith(".")
    )
    for class_dir in class_dirs:
        label = _label_for(source, class_dir.name, mapping)
        if label is None:
            continue
        for path in sorted(class_dir.rglob("*")):
            if path.is_file() and path.suffix.lower() in ALLOWED_EXTENSIONS:
                try:
                    with Image.open(path) as image:
                        image.verify()
                    record = {
                        "path": str(path.resolve()),
                        "label": label,
                        "source": source,
                    }
                    if source == "fieldplant":
                        match = FIELDPLANT_CROP_GROUP.search(path.stem)
                        if match:
                            record["group_id"] = match.group(1)
                    records.append(record)
                except (UnidentifiedImageError, OSError, ValueError):
                    print(f"Skipping unreadable image: {path}")
    return records


def _split_by_group(records, validation_fraction, test_fraction, rng):
    groups = defaultdict(list)
    labels_by_group = {}
    groups_by_primary_label = defaultdict(list)
    for record in records:
        group_id = record.get("group_id", record["path"])
        groups.setdefault(group_id, []).append(record)
    for group_id, group_records in groups.items():
        label_counts = Counter(record["label"] for record in group_records)
        labels_by_group[group_id] = set(label_counts)
        primary_label = min(
            label_counts,
            key=lambda label: (-label_counts[label], label),
        )
        groups_by_primary_label[primary_label].append(group_id)

    group_counts_by_label = {}
    for labels in labels_by_group.values():
        for label in labels:
            group_counts_by_label[label] = group_counts_by_label.get(label, 0) + 1

    remaining_groups_by_label = dict(group_counts_by_label)
    assigned = {"train": [], "validation": [], "test": []}

    for primary_label in sorted(groups_by_primary_label):
        group_ids = groups_by_primary_label[primary_label]
        rng.shuffle(group_ids)
        original_group_count = len(group_ids)

        test_target = (
            max(1, round(original_group_count * test_fraction))
            if test_fraction and original_group_count >= 2 else 0
        )
        test_selected = []
        for group_id in group_ids:
            if len(test_selected) >= test_target:
                break
            labels = labels_by_group[group_id]
            if any(remaining_groups_by_label[label] <= 1 for label in labels):
                continue
            test_selected.append(group_id)
            for label in labels:
                remaining_groups_by_label[label] -= 1

        for group_id in test_selected:
            assigned["test"].extend(groups[group_id])

        remaining_ids = [
            group_id for group_id in group_ids if group_id not in set(test_selected)
        ]
        validation_target = (
            max(1, round(len(remaining_ids) * validation_fraction))
            if validation_fraction and len(remaining_ids) >= 3 else 0
        )
        validation_selected = []
        for group_id in remaining_ids:
            if len(validation_selected) >= validation_target:
                break
            labels = labels_by_group[group_id]
            if any(remaining_groups_by_label[label] <= 1 for label in labels):
                continue
            validation_selected.append(group_id)
            for label in labels:
                remaining_groups_by_label[label] -= 1

        for group_id in validation_selected:
            assigned["validation"].extend(groups[group_id])
        selected = set(test_selected) | set(validation_selected)
        assigned["train"].extend(
            record
            for group_id in group_ids
            if group_id not in selected
            for record in groups[group_id]
        )

    return assigned


def _split_by_class(records, validation_fraction, test_fraction, rng):
    if any("group_id" in record for record in records):
        return _split_by_group(records, validation_fraction, test_fraction, rng)

    result = {"train": [], "validation": [], "test": []}
    by_label = {}
    for record in records:
        by_label.setdefault(record["label"], []).append(record)

    for label in sorted(by_label):
        examples = by_label[label]
        rng.shuffle(examples)
        test_count = 0
        if test_fraction and len(examples) >= 3:
            test_count = max(1, round(len(examples) * test_fraction))
        after_test = len(examples) - test_count
        validation_count = 0
        if validation_fraction and after_test >= 2:
            validation_count = max(1, round(after_test * validation_fraction))
        train_count = len(examples) - test_count - validation_count
        if train_count < 1:
            raise ValueError(f"Not enough training images for class {label!r}.")

        result["train"].extend(examples[:train_count])
        if validation_count:
            result["validation"].extend(
                examples[train_count:train_count + validation_count]
            )
        if test_count:
            result["test"].extend(examples[train_count + validation_count:])
    return result


def _source_splits(root, source, mapping, seed):
    if not root.is_dir():
        raise FileNotFoundError(f"{source} dataset folder not found: {root}")
    named_splits = {}
    for split_name, aliases in SPLIT_ALIASES.items():
        match = next(
            (root / alias for alias in aliases if (root / alias).is_dir()),
            None,
        )
        if match is not None:
            named_splits[split_name] = match

    rng = random.Random(seed)
    if "train" not in named_splits and "test" not in named_splits:
        records = _collect_folder(root, source, mapping)
        if not records:
            raise ValueError(f"No supported images found under {root}.")
        return _split_by_class(records, 0.15, 0.15, rng)

    if "train" not in named_splits:
        raise ValueError(f"{source} has a test split but no train split under {root}.")
    train_records = _collect_folder(named_splits["train"], source, mapping)
    if not train_records:
        raise ValueError(f"No supported training images found under {named_splits['train']}.")

    test_records = (
        _collect_folder(named_splits["test"], source, mapping)
        if "test" in named_splits else []
    )

    if "validation" in named_splits:
        validation_records = _collect_folder(
            named_splits["validation"], source, mapping
        )
        if "test" not in named_splits:
            generated = _split_by_class(train_records, 0.0, 0.15, rng)
            train_records = generated["train"]
            test_records = generated["test"]
    else:
        generated = _split_by_class(
            train_records,
            0.15,
            0.15 if "test" not in named_splits else 0.0,
            rng,
        )
        train_records = generated["train"]
        validation_records = generated["validation"]
        if "test" not in named_splits:
            test_records = generated["test"]

    if "test" in named_splits:
        test_records = _collect_folder(named_splits["test"], source, mapping)
    return {
        "train": train_records,
        "validation": validation_records,
        "test": test_records,
    }


def load_combined_splits(
    fieldplant_dir=None,
    plantdoc_dir=None,
    mapping=None,
    seed=42,
    sources=None,
):
    """Load selected sources without mixing their source split rules."""
    roots = {
        "fieldplant": Path(fieldplant_dir) if fieldplant_dir is not None else None,
        "plantdoc": Path(plantdoc_dir) if plantdoc_dir is not None else None,
    }
    if sources is None:
        sources = [name for name, root in roots.items() if root is not None]
    if not sources or len(set(sources)) != len(sources):
        raise ValueError("Select one or more unique dataset sources.")
    if any(source not in roots for source in sources):
        raise ValueError("Supported dataset sources are fieldplant and plantdoc.")
    missing_roots = [source for source in sources if roots[source] is None]
    if missing_roots:
        raise ValueError(
            "Dataset paths are required for sources: " + ", ".join(missing_roots)
        )
    if mapping is None:
        mapping = {}

    combined = {split: [] for split in ("train", "validation", "test")}
    for source in sources:
        source_splits = _source_splits(roots[source], source, mapping, seed)
        for split, records in source_splits.items():
            combined[split].extend(records)

    classes = sorted({record["label"] for record in combined["train"]})
    if len(classes) < 2:
        raise ValueError(
            "Training requires at least two mapped classes with training images."
        )
    unknown = sorted({
        record["label"]
        for split in ("validation", "test")
        for record in combined[split]
        if record["label"] not in classes
    })
    if unknown:
        raise ValueError(
            "Validation/test labels have no training images: " + ", ".join(unknown)
        )
    return combined, classes
