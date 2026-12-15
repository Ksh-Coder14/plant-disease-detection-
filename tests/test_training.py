import unittest
from collections import Counter

from train import make_balanced_record_dataset


class TrainingSamplingTests(unittest.TestCase):
    def test_balanced_sampling_does_not_follow_raw_class_imbalance(self):
        records = [
            {"path": f"class-a-{index}.jpg", "label": "class-a"}
            for index in range(1000)
        ] + [{"path": "class-b.jpg", "label": "class-b"}]
        dataset = make_balanced_record_dataset(
            records, {"class-a": 0, "class-b": 1}
        )

        sampled = list(dataset.take(200).as_numpy_iterator())
        counts = Counter(int(label) for _, label, _, _, _ in sampled)

        self.assertLess(abs(counts[0] - counts[1]), 40)

    def test_balanced_sampling_requires_records_for_each_class(self):
        with self.assertRaisesRegex(ValueError, "every configured class"):
            make_balanced_record_dataset(
                [{"path": "class-a.jpg", "label": "class-a"}],
                {"class-a": 0, "class-b": 1},
            )

    def test_sampler_keeps_class_balance_with_plant_labels(self):
        records = [
            {"path": "apple-scab.jpg", "label": "apple-scab"},
            {"path": "apple-rust.jpg", "label": "apple-rust"},
            {"path": "potato-blight.jpg", "label": "potato-blight"},
        ]
        dataset = make_balanced_record_dataset(
            records,
            {"apple-scab": 0, "apple-rust": 1, "potato-blight": 2},
            {
                "apple-scab": "Apple",
                "apple-rust": "Apple",
                "potato-blight": "Potato",
            },
            {"Apple": 0, "Potato": 1},
        )

        sampled = list(dataset.take(300).as_numpy_iterator())
        plant_counts = Counter(int(plant) for _, _, plant, _, _ in sampled)
        class_counts = Counter(int(label) for _, label, _, _, _ in sampled)
        loss_weights = {
            int(label): float(plant_weight)
            for _, label, _, _, plant_weight in sampled
        }

        self.assertLess(max(class_counts.values()) - min(class_counts.values()), 40)
        self.assertGreater(plant_counts[0], plant_counts[1])
        self.assertAlmostEqual(
            loss_weights[2], 2 * loss_weights[0], places=5
        )


if __name__ == "__main__":
    unittest.main()
