import unittest
import numpy as np

from src.vision import clamp_box, match_embedding


class VisionUtilityTests(unittest.TestCase):
    def test_clamp_box(self):
        self.assertEqual(clamp_box((-10, 5, 120, 90), 100, 80), (0, 5, 100, 80))
        self.assertIsNone(clamp_box((10, 10, 10, 20), 100, 80))
        self.assertIsNone(clamp_box((110, 10, 120, 20), 100, 80))

    def test_known_match_and_unknown_rejection(self):
        known = {"Asha": np.array([1.0, 0.0, 0.0], dtype=np.float32)}
        name, distance = match_embedding(known, np.array([0.99, 0.01, 0.0]), 0.2)
        self.assertEqual(name, "Asha")
        self.assertLess(distance, 0.2)

        name, distance = match_embedding(known, np.array([0.0, 1.0, 0.0]), 0.2)
        self.assertEqual(name, "Unknown")
        self.assertGreater(distance, 0.2)

    def test_invalid_embeddings_rejected(self):
        known = {"Asha": np.array([1.0, 0.0])}
        self.assertEqual(match_embedding(known, np.zeros(2), 1.0)[0], "Unknown")
        self.assertEqual(match_embedding(known, np.array([np.nan, 1.0]), 1.0)[0], "Unknown")
        self.assertEqual(match_embedding({}, np.array([1.0, 0.0]), 1.0)[0], "Unknown")

    def test_dimension_mismatch_is_ignored(self):
        known = {"wrong": np.array([1.0, 0.0]), "right": np.array([1.0, 0.0, 0.0])}
        self.assertEqual(match_embedding(known, np.array([1.0, 0.0, 0.0]), 0.1)[0], "right")


if __name__ == "__main__":
    unittest.main()
