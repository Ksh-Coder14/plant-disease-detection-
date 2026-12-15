import io
import unittest

import numpy as np

from utils import (
    assess_image_quality,
    checkpoint_matches,
    file_sha256,
    load_original_rgb,
    load_rgb_image,
)


class ImageHandlingTests(unittest.TestCase):
    def test_checkpoint_fingerprint_is_stable_across_file_timestamps(self):
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "checkpoint.bin"
            path.write_bytes(b"checkpoint contents")
            digest = file_sha256(path)
            path.touch()

            self.assertTrue(
                checkpoint_matches(
                    {"checkpoint_sha256": digest},
                    file_sha256(path),
                    path.stat().st_mtime_ns,
                    "checkpoint_sha256",
                    "checkpoint_mtime_ns",
                )
            )
            self.assertFalse(
                checkpoint_matches(
                    {"checkpoint_sha256": "different"},
                    digest,
                    path.stat().st_mtime_ns,
                    "checkpoint_sha256",
                    "checkpoint_mtime_ns",
                )
            )
            self.assertTrue(
                checkpoint_matches(
                    {"checkpoint_mtime_ns": 123},
                    digest,
                    123,
                    "checkpoint_sha256",
                    "checkpoint_mtime_ns",
                )
            )

    def test_model_input_resize_matches_training_pipeline(self):
        from PIL import Image
        import tempfile
        from pathlib import Path
        import tensorflow as tf

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "leaf.png"
            source = np.zeros((257, 181, 3), dtype=np.uint8)
            source[31:190, 45:120] = (32, 180, 90)
            Image.fromarray(source).save(path)

            expected = tf.image.resize(
                tf.io.decode_image(
                    tf.io.read_file(str(path)),
                    channels=3,
                    expand_animations=False,
                ),
                (224, 224),
            ).numpy()
            actual = load_rgb_image(path)
            uploaded = load_rgb_image(io.BytesIO(path.read_bytes()))

        np.testing.assert_array_equal(actual, expected)
        np.testing.assert_array_equal(uploaded, expected)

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
