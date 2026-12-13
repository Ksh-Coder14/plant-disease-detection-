import json
from pathlib import Path
import tempfile
import unittest

from PIL import Image

from dataset_pipeline import load_class_mapping, load_combined_splits


def add_images(root, split, label, count):
    folder = Path(root) / split / label if split else Path(root) / label
    folder.mkdir(parents=True, exist_ok=True)
    for index in range(count):
        Image.new("RGB", (4, 4), color=(index, index, index)).save(
            folder / f"{index}.jpg"
        )


class DatasetPipelineTests(unittest.TestCase):
    def test_selected_source_can_train_without_unavailable_other_dataset(self):
        with tempfile.TemporaryDirectory() as temp:
            plantdoc = Path(temp) / "plantdoc"
            for label in ("healthy", "diseased"):
                add_images(plantdoc, "train", label, 8)
                add_images(plantdoc, "test", label, 2)

            splits, classes = load_combined_splits(
                plantdoc_dir=plantdoc,
                mapping={},
                seed=7,
                sources=("plantdoc",),
            )

            self.assertEqual(classes, ["diseased", "healthy"])
            self.assertEqual(
                {row["source"] for rows in splits.values() for row in rows},
                {"plantdoc"},
            )
            self.assertEqual(len(splits["test"]), 4)

    def test_splits_are_deterministic_and_keep_source_labels(self):
        with tempfile.TemporaryDirectory() as temp:
            fieldplant = Path(temp) / "fieldplant"
            plantdoc = Path(temp) / "plantdoc"
            for label in ("disease_a", "disease_b"):
                add_images(fieldplant, None, label, 10)
                add_images(plantdoc, None, label, 10)

            first, classes = load_combined_splits(
                fieldplant, plantdoc, {}, seed=23
            )
            second, _ = load_combined_splits(fieldplant, plantdoc, {}, seed=23)

            self.assertEqual(classes, ["disease_a", "disease_b"])
            self.assertEqual(first, second)
            for label in classes:
                for split, records in first.items():
                    self.assertTrue(any(row["label"] == label for row in records))
            for source in ("fieldplant", "plantdoc"):
                paths = [
                    row["path"]
                    for split in first.values()
                    for row in split
                    if row["source"] == source
                ]
                self.assertEqual(len(paths), len(set(paths)))

    def test_official_test_split_is_preserved_and_aliases_are_case_insensitive(self):
        with tempfile.TemporaryDirectory() as temp:
            fieldplant = Path(temp) / "fieldplant"
            plantdoc = Path(temp) / "plantdoc"
            add_images(fieldplant, "train", "tomato_healthy", 4)
            add_images(fieldplant, "test", "tomato_healthy", 2)
            add_images(fieldplant, "train", "tomato_disease", 4)
            add_images(fieldplant, "test", "tomato_disease", 2)
            add_images(plantdoc, "train", "Grape Leaf", 4)
            add_images(plantdoc, "test", "Grape Leaf", 2)
            add_images(plantdoc, "train", "Grape Leaf Black Rot", 4)
            add_images(plantdoc, "test", "Grape Leaf Black Rot", 2)

            mapping_file = Path(temp) / "mapping.json"
            mapping_file.write_text(json.dumps({
                "plantdoc": {
                    "grape leaf": "grape_healthy",
                    "grape leaf black rot": "grape_black_rot",
                },
                "fieldplant": {
                    "tomato_healthy": "tomato_healthy_canonical",
                    "tomato_disease": "tomato_disease_canonical",
                },
            }), encoding="utf-8")
            mapping = load_class_mapping(mapping_file)
            splits, classes = load_combined_splits(
                fieldplant, plantdoc, mapping, seed=5
            )

            self.assertIn("grape_healthy", classes)
            self.assertIn("grape_black_rot", classes)
            self.assertIn("tomato_healthy_canonical", classes)
            official_test = [
                row["path"] for row in splits["test"]
                if row["source"] == "plantdoc"
            ]
            self.assertEqual(len(official_test), 4)
            self.assertTrue(all(
                Path(path).parent.parent.name == "test" for path in official_test
            ))


if __name__ == "__main__":
    unittest.main()
