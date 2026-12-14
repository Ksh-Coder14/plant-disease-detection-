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
        counts = Counter(int(label) for _, label in sampled)

        self.assertLess(abs(counts[0] - counts[1]), 40)

    def test_balanced_sampling_requires_records_for_each_class(self):
        with self.assertRaisesRegex(ValueError, "every configured class"):
            make_balanced_record_dataset(
                [{"path": "class-a.jpg", "label": "class-a"}],
                {"class-a": 0, "class-b": 1},
            )


if __name__ == "__main__":
    unittest.main()
