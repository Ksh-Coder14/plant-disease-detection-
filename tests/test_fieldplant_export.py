from pathlib import Path
import tempfile
import unittest

from PIL import Image

try:
    import yaml
except ImportError:
    yaml = None

from download_datasets import prepare_fieldplant_export


@unittest.skipIf(yaml is None, "PyYAML is not installed.")
class FieldPlantExportTests(unittest.TestCase):
    def test_yolo_annotations_become_class_folders_with_cropped_images(self):
        with tempfile.TemporaryDirectory() as temp:
            export = Path(temp) / "export"
            image_dir = export / "train" / "images"
            label_dir = export / "train" / "labels"
            image_dir.mkdir(parents=True)
            label_dir.mkdir(parents=True)
            (export / "data.yaml").write_text(
                "names:\n  0: tomato_late_blight\n", encoding="utf-8"
            )
            Image.new("RGB", (20, 20), color=(10, 20, 30)).save(
                image_dir / "leaf.jpg"
            )
            (label_dir / "leaf.txt").write_text(
                "0 0.5 0.5 0.5 0.5\n", encoding="utf-8"
            )
            destination = Path(temp) / "prepared"

            prepare_fieldplant_export(export, destination)

            crops = list(
                (destination / "train" / "tomato_late_blight").glob("leaf_*.jpg")
            )
            self.assertEqual(len(crops), 1)
            crop = crops[0]
            self.assertTrue(crop.is_file())
            with Image.open(crop) as image:
                self.assertEqual(image.size, (10, 10))


if __name__ == "__main__":
    unittest.main()
