import unittest

import numpy as np

from plant_taxonomy import (
    decode_hierarchical_predictions,
    plant_for_class,
    plant_names_for_classes,
)


class PlantTaxonomyTests(unittest.TestCase):
    def test_resolves_dataset_label_styles_to_plant_types(self):
        labels = [
            "Apple Scab Leaf",
            "Bell_pepper leaf spot",
            "Grape___Black_rot",
            "Soyabean leaf",
        ]

        self.assertEqual(
            [plant_for_class(label) for label in labels],
            ["Apple", "Bell pepper", "Grape", "Soybean"],
        )
        self.assertEqual(
            plant_names_for_classes(labels),
            ["Apple", "Bell pepper", "Grape", "Soybean"],
        )

    def test_hierarchical_decoder_rejects_cross_plant_class(self):
        class_names = ["Apple Scab Leaf", "Apple rust leaf", "Potato leaf early blight"]
        plant_names = ["Apple", "Potato"]
        class_probabilities = np.asarray([[0.24, 0.13, 0.63]])
        plant_probabilities = np.asarray([[0.82, 0.18]])

        predicted, predicted_plants, conditional = decode_hierarchical_predictions(
            class_probabilities,
            plant_probabilities,
            class_names,
            plant_names,
        )

        self.assertEqual(int(predicted[0]), 0)
        self.assertEqual(int(predicted_plants[0]), 0)
        self.assertAlmostEqual(float(conditional[0, 0]), 0.24 / 0.37)
        self.assertAlmostEqual(float(conditional[0, 1]), 0.13 / 0.37)
        self.assertEqual(float(conditional[0, 2]), 0.0)

    def test_unknown_plant_label_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "Cannot determine"):
            plant_for_class("Unknown crop disease")


if __name__ == "__main__":
    unittest.main()
