import unittest

import numpy as np

from utils import assess_image_quality, load_original_rgb


class ImageHandlingTests(unittest.TestCase):
    def test_original_loader_preserves_resolution(self):
        from PIL import Image
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "leaf.png"
            Image.fromarray(np.zeros((180, 320, 3), dtype=np.uint8)).save(path)
            image = load_original_rgb(path)

        self.assertEqual(image.shape[:2], (180, 320))

    def test_quality_assessment_reports_resolution(self):
        image = np.zeros((180, 320, 3), dtype=np.uint8)
        quality = assess_image_quality(image)

        self.assertEqual(quality["width"], 320)
        self.assertEqual(quality["height"], 180)
        self.assertIn("Resolution is below 224", " ".join(quality["reasons"]))


if __name__ == "__main__":
    unittest.main()
