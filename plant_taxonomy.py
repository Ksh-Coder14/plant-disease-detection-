"""Plant taxonomy helpers for the combined plant/disease labels."""
import re


_PLANT_ALIASES = (
    ("bell pepper", "Bell pepper"),
    ("blueberry", "Blueberry"),
    ("strawberry", "Strawberry"),
    ("raspberry", "Raspberry"),
    ("soyabean", "Soybean"),
    ("soybean", "Soybean"),
    ("cassava", "Cassava"),
    ("cherry", "Cherry"),
    ("tomato", "Tomato"),
    ("potato", "Potato"),
    ("apple", "Apple"),
    ("grape", "Grape"),
    ("peach", "Peach"),
    ("squash", "Squash"),
    ("corn", "Corn"),
)


def plant_for_class(class_name):
    """Resolve the plant prefix in a dataset class label."""
    normalized = re.sub(r"[_\s]+", " ", str(class_name)).strip().casefold()
    for alias, plant in _PLANT_ALIASES:
        if normalized == alias or normalized.startswith(alias + " "):
            return plant
    raise ValueError(f"Cannot determine the plant type for class {class_name!r}.")


def plant_names_for_classes(class_names):
    """Return a stable list of the plant types represented by class labels."""
    return sorted({plant_for_class(name) for name in class_names}, key=str.casefold)


def decode_hierarchical_predictions(
    class_probabilities, plant_probabilities, class_names, plant_names
):
    """Choose a class only from the plant predicted by the auxiliary plant head."""
    import numpy as np

    class_probabilities = np.asarray(class_probabilities)
    plant_probabilities = np.asarray(plant_probabilities)
    if class_probabilities.ndim != 2 or plant_probabilities.ndim != 2:
        raise ValueError("Class and plant probabilities must be two-dimensional.")
    if class_probabilities.shape[0] != plant_probabilities.shape[0]:
        raise ValueError("Class and plant probabilities must have matching batches.")
    if class_probabilities.shape[1] != len(class_names):
        raise ValueError("Class probabilities do not match the class-name list.")
    if plant_probabilities.shape[1] != len(plant_names):
        raise ValueError("Plant probabilities do not match the plant-name list.")

    class_to_plant = [plant_for_class(name) for name in class_names]
    plant_to_index = {name: index for index, name in enumerate(plant_names)}
    unknown_plants = sorted(set(class_to_plant) - set(plant_to_index))
    if unknown_plants:
        raise ValueError(
            "Plant names are missing classes for: " + ", ".join(unknown_plants)
        )

    predicted_plants = np.argmax(plant_probabilities, axis=1)
    predicted_classes = np.empty(len(class_probabilities), dtype=np.int64)
    conditional_class_probabilities = np.zeros_like(class_probabilities)
    for row, plant_index in enumerate(predicted_plants):
        compatible = [
            index for index, plant in enumerate(class_to_plant)
            if plant_to_index[plant] == plant_index
        ]
        compatible_probabilities = class_probabilities[row, compatible]
        total = float(compatible_probabilities.sum())
        if total <= 0:
            raise ValueError("Class probabilities for the predicted plant sum to zero.")
        conditional_class_probabilities[row, compatible] = (
            compatible_probabilities / total
        )
        predicted_classes[row] = compatible[
            int(np.argmax(compatible_probabilities))
        ]
    return (
        predicted_classes,
        predicted_plants,
        conditional_class_probabilities,
    )
