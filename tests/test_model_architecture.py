import unittest
import tempfile
from pathlib import Path

try:
    import tensorflow as tf
except ImportError:
    tf = None


@unittest.skipIf(tf is None, "TensorFlow is not installed.")
class ModelArchitectureTests(unittest.TestCase):
    def test_effnet_features_feed_mobilenet_classifier(self):
        from model import build_model

        model, efficientnet, mobilenet = build_model(
            3, 2, pretrained=False
        )
        self.assertEqual(model.input_shape, (None, 224, 224, 3))
        self.assertEqual(model.output_shape, [(None, 3), (None, 2)])
        self.assertEqual(efficientnet.name, "efficientnetb0")
        self.assertEqual(mobilenet.name, "mobilenetv2_classifier")
        self.assertTrue(efficientnet.trainable)
        self.assertTrue(mobilenet.trainable)
        self.assertTrue(any(
            layer.trainable
            for layer in efficientnet.layers
            if isinstance(layer, tf.keras.layers.BatchNormalization)
        ))
        self.assertEqual(efficientnet.input_shape, (None, 224, 224, 3))
        self.assertEqual(mobilenet.input_shape, (None, 224, 224, 3))
        layer_names = [layer.name for layer in model.layers]
        self.assertLess(
            layer_names.index(efficientnet.name),
            layer_names.index(mobilenet.name),
        )
        self.assertEqual(
            tuple(model.get_layer("feature_fusion").output.shape),
            (None, 2560),
        )
        self.assertEqual(
            model.name,
            "plant_disease_hierarchical_efficientnetb0_mobilenetv2",
        )
        probabilities = model(tf.zeros((1, 224, 224, 3)), training=False)
        self.assertEqual(
            tuple(probabilities["class_probabilities"].shape), (1, 3)
        )
        self.assertEqual(
            tuple(probabilities["plant_probabilities"].shape), (1, 2)
        )
        self.assertAlmostEqual(
            float(tf.reduce_sum(probabilities["class_probabilities"][0])),
            1.0,
            places=5,
        )
        self.assertAlmostEqual(
            float(tf.reduce_sum(probabilities["plant_probabilities"][0])),
            1.0,
            places=5,
        )
        with tempfile.TemporaryDirectory() as temp:
            checkpoint = Path(temp) / "model.keras"
            model.save(checkpoint)
            restored = tf.keras.models.load_model(checkpoint)
            self.assertEqual(restored.name, model.name)
            restored_probabilities = restored(
                tf.zeros((1, 224, 224, 3)), training=False
            )
            self.assertEqual(
                tuple(restored_probabilities["class_probabilities"].shape),
                (1, 3),
            )
            self.assertEqual(
                tuple(restored_probabilities["plant_probabilities"].shape),
                (1, 2),
            )


if __name__ == "__main__":
    unittest.main()
